"""Street-view damage scenario generation: fine-tune, sample, and evaluate.

Fine-tunes an InstructPix2Pix (SD 1.5) checkpoint on pre->post hurricane pairs.
The 8-channel UNet input concatenates the noisy post-image latent with the
pre-disaster image latent, and the instruction prompt encodes the hurricane
scenario. Training uses the spatial train split only; generation and
evaluation run on held-out splits with no post-disaster inputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import LABEL_ORDER

BASE_MODEL = "timbrooks/instruct-pix2pix"
# Hurricane Milton forecast context is spatially constant across Horseshoe Beach,
# so the scenario enters as a global instruction prompt.
SCENARIO_PROMPT = (
    "Show this street after Hurricane Milton: 95-knot winds, hurricane-force wind field, "
    "storm surge up to 15 feet, fallen trees, debris, and structural damage where vulnerable."
)
# Severity-conditioned prompts: the severity token is the only controlled variable.
SEVERITY_PROMPTS = {
    "mild": (
        "Show this street after Hurricane Milton with MILD damage: vegetation and buildings "
        "mostly intact, scattered small debris only, roads passable."
    ),
    "Moderate": (
        "Show this street after Hurricane Milton with MODERATE damage: fallen branches and "
        "some downed trees, scattered debris piles, minor structural damage to roofs and fences."
    ),
    "Severe": (
        "Show this street after Hurricane Milton with SEVERE damage: destroyed or heavily "
        "damaged structures, many fallen trees, heavy debris fields, storm-surge flooding damage."
    ),
}
# Hypothetical-intensity prompts for the scenario-controllability probe.
CONTROLLABILITY_PROMPTS = {
    "cat1": (
        "Show this street after a Category 1 hurricane: 70-knot winds, minor storm surge, "
        "light damage where vulnerable."
    ),
    "cat5": (
        "Show this street after a Category 5 hurricane: 140-knot winds, catastrophic 20-foot "
        "storm surge, devastating damage."
    ),
    "severity_mild": SEVERITY_PROMPTS["mild"],
    "severity_severe": SEVERITY_PROMPTS["Severe"],
}
TRAIN_SIZE = (256, 512)  # (height, width): half-resolution 2:1 panoramas


class PairDataset:
    """Pre/post image-pair dataset; module-level so Windows spawn workers can pickle it."""

    def __init__(self, frame: pd.DataFrame, root: Path, size: tuple[int, int] = TRAIN_SIZE):
        self.frame = frame
        self.root = root
        self.size = size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        import torch

        row = self.frame.iloc[index]
        flip = np.random.rand() < 0.5
        pre = load_image_array(self.root / row["pre_image"], self.size, flip)
        post = load_image_array(self.root / row["post_image"], self.size, flip)
        label_index = LABEL_ORDER.index(row["target_human_damage_perception"])
        return torch.from_numpy(pre), torch.from_numpy(post), label_index


def load_pairs(manifest_csv: str | Path, splits_csv: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv(splits_csv, dtype=str, keep_default_na=False)
    data = manifest.merge(splits[["sample_id", "split", "spatial_group_id"]], on="sample_id", how="inner")
    data["target_human_damage_perception"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""),
        data["human_damage_perception"],
    )
    return data[data["target_human_damage_perception"].isin(LABEL_ORDER)].reset_index(drop=True)


def train_generation_model(
    data_root: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    output_dir: str | Path = "outputs/generation/ip2p_milton",
    base_model: str = BASE_MODEL,
    max_steps: int = 12000,
    batch_size: int = 4,
    gradient_accumulation: int = 2,
    learning_rate: float = 5e-5,
    seed: int = 13,
    severity_conditioned: bool = False,
) -> dict:
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from torch.utils.data import DataLoader
    from transformers import CLIPTextModel, CLIPTokenizer

    torch.manual_seed(seed)
    device = torch.device("cuda")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_pairs(manifest_csv, splits_csv)
    train_data = data[data["split"].eq("train")].reset_index(drop=True)
    print(f"Training pairs: {len(train_data)} (train split only)")

    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.train()

    def encode_prompt(prompt: str):
        tokens = tokenizer(
            prompt, max_length=tokenizer.model_max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        ).input_ids.to(device)
        with torch.no_grad():
            return text_encoder(tokens)[0]

    if severity_conditioned:
        # One embedding per severity level, indexed by the batch's label ids.
        label_embeds = torch.cat([encode_prompt(SEVERITY_PROMPTS[label]) for label in LABEL_ORDER])
    else:
        prompt_embeds = encode_prompt(SCENARIO_PROMPT)
    empty_embeds = encode_prompt("")

    loader = DataLoader(
        PairDataset(train_data, Path(data_root)),
        batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True,
    )

    optimizer = torch.optim.AdamW(unet.parameters(), lr=learning_rate, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler()
    losses: list[float] = []
    step = 0
    while step < max_steps:
        for pre, post, labels in loader:
            if step >= max_steps:
                break
            pre = pre.to(device, non_blocking=True)
            post = post.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad(), torch.cuda.amp.autocast():
                latents = vae.encode(post).latent_dist.sample() * vae.config.scaling_factor
                pre_latents = vae.encode(pre).latent_dist.mode()
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            )
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)
            # 5% image-condition dropout preserves classifier-free guidance over the pre-image.
            drop = torch.rand(latents.shape[0], device=device) < 0.05
            pre_latents[drop] = 0.0
            model_input = torch.cat([noisy, pre_latents], dim=1)
            if severity_conditioned:
                embeds = label_embeds[labels].clone()
                # 5% text dropout keeps classifier-free guidance over the severity prompt.
                text_drop = torch.rand(latents.shape[0], device=device) < 0.05
                embeds[text_drop] = empty_embeds[0]
            else:
                embeds = prompt_embeds.expand(latents.shape[0], -1, -1)

            with torch.cuda.amp.autocast():
                pred = unet(model_input, timesteps, encoder_hidden_states=embeds).sample
                loss = torch.nn.functional.mse_loss(pred.float(), noise.float()) / gradient_accumulation
            scaler.scale(loss).backward()
            if (step + 1) % gradient_accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss) * gradient_accumulation)
            step += 1
            if step % 200 == 0 or step == 1:
                print(f"step {step}/{max_steps} loss {np.mean(losses[-200:]):.4f}", flush=True)
            if step % 4000 == 0:
                unet.save_pretrained(out_dir / f"unet_step{step}")

    unet.save_pretrained(out_dir / "unet_final")
    payload = {
        "base_model": base_model,
        "train_pairs": int(len(train_data)),
        "max_steps": max_steps,
        "batch_size": batch_size,
        "final_loss_mean_last_500": round(float(np.mean(losses[-500:])), 4),
        "severity_conditioned": severity_conditioned,
        "prompts": SEVERITY_PROMPTS if severity_conditioned else SCENARIO_PROMPT,
        "unet_dir": (out_dir / "unet_final").as_posix(),
    }
    (out_dir / "train_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def generate_scenarios(
    data_root: str | Path,
    unet_dir: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    output_dir: str | Path = "outputs/generation/ip2p_milton/generated_test",
    base_model: str = BASE_MODEL,
    split: str = "test",
    num_inference_steps: int = 30,
    image_guidance_scale: float = 1.6,
    guidance_scale: float = 6.0,
    seed: int = 13,
    prompt_mode: str = "constant",
    predictions_csv: str | Path | None = None,
    prediction_model_key: str = "image_deep_env_hazard/random_forest_balanced",
    prompt_override: str | None = None,
    limit: int | None = None,
) -> dict:
    """Generate scenarios for a split.

    prompt_mode: 'constant' uses SCENARIO_PROMPT; 'ground_truth' uses the sample's
    observed severity prompt (oracle conditioning, evaluation only); 'predicted'
    uses out-of-fold predicted severity from predictions_csv (the deployable
    predict-then-generate pipeline); 'override' uses prompt_override verbatim."""

    import torch
    from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
    from PIL import Image

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unet = UNet2DConditionModel.from_pretrained(unet_dir, torch_dtype=torch.float16)
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        base_model, unet=unet, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    data = load_pairs(manifest_csv, splits_csv)
    subset = data[data["split"].eq(split)].reset_index(drop=True)
    if limit:
        subset = subset.head(limit)

    predicted_labels: dict[str, str] = {}
    if prompt_mode == "predicted":
        oof = pd.read_csv(predictions_csv, dtype=str)
        oof = oof[oof["model_key"].eq(prediction_model_key)]
        predicted_labels = oof.set_index("sample_id")["predicted"].to_dict()

    def prompt_for(row) -> str:
        if prompt_mode == "constant":
            return SCENARIO_PROMPT
        if prompt_mode == "ground_truth":
            return SEVERITY_PROMPTS[row["target_human_damage_perception"]]
        if prompt_mode == "predicted":
            return SEVERITY_PROMPTS[predicted_labels[row["sample_id"]]]
        if prompt_mode == "override":
            return prompt_override
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    root = Path(data_root)
    for index, row in subset.iterrows():
        target = out_dir / f"{row['sample_id']}.png"
        if target.exists():
            continue
        with Image.open(root / row["pre_image"]) as image:
            pre = image.convert("RGB").resize((TRAIN_SIZE[1], TRAIN_SIZE[0]), Image.Resampling.BILINEAR)
        result = pipe(
            prompt_for(row),
            image=pre,
            num_inference_steps=num_inference_steps,
            image_guidance_scale=image_guidance_scale,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        result.save(target)
        if (index + 1) % 25 == 0 or index == len(subset) - 1:
            print(f"generated {index + 1}/{len(subset)}", flush=True)

    payload = {
        "split": split,
        "count": int(len(subset)),
        "prompt_mode": prompt_mode,
        "output_dir": out_dir.as_posix(),
    }
    (out_dir / "generation_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_controllability_test(
    data_root: str | Path,
    unet_dir: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    output_dir: str | Path = "outputs/generation/controllability",
    split: str = "test",
    subset_size: int = 100,
    backbone: str = "dinov2_vitb14",
    seed: int = 13,
) -> dict:
    """Generate the same streets under hypothetical scenario prompts (Cat 1 vs Cat 5,
    mild vs severe) and measure how the probe-read severity distribution responds."""

    import torch
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .embeddings import load_backbone, load_image_tensor

    out_dir = Path(output_dir)
    data = load_pairs(manifest_csv, splits_csv)
    subset = (
        data[data["split"].eq(split)]
        .groupby("target_human_damage_perception", group_keys=False)
        .apply(lambda g: g.head(max(1, subset_size // 3)))
        .reset_index(drop=True)
    )

    for condition, prompt in CONTROLLABILITY_PROMPTS.items():
        condition_dir = out_dir / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        generate_subset(data_root, unet_dir, subset, prompt, condition_dir, seed)

    device = torch.device("cuda")
    model, input_size, embed_fn = load_backbone(backbone, device)

    post_embeddings = pd.read_csv("outputs/features/post_image_deep_embeddings.csv")
    train_data = data[data["split"].eq("train")]
    train_embed = (
        train_data[["sample_id"]].merge(post_embeddings, on="sample_id", how="left")
        .drop(columns=["sample_id"]).to_numpy(dtype=np.float32)
    )
    probe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=13),
    )
    probe.fit(train_embed, train_data["target_human_damage_perception"].to_numpy())

    results = {"split": split, "subset_size": int(len(subset)), "conditions": {}}
    with torch.inference_mode():
        for condition in CONTROLLABILITY_PROMPTS:
            condition_dir = out_dir / condition
            matrix = np.stack(
                [
                    embed_fn(
                        model,
                        load_image_tensor(condition_dir / f"{sid}.png", input_size).unsqueeze(0).to(device),
                    ).float().cpu().numpy()[0]
                    for sid in subset["sample_id"]
                ]
            )
            pred = probe.predict(matrix)
            severity_score = float(
                np.mean([{"mild": 0.0, "Moderate": 1.0, "Severe": 2.0}[p] for p in pred])
            )
            results["conditions"][condition] = {
                "prompt": CONTROLLABILITY_PROMPTS[condition],
                "probe_distribution": {
                    label: int((pred == label).sum()) for label in LABEL_ORDER
                },
                "mean_severity_score": round(severity_score, 4),
            }

    (out_dir / "controllability_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def generate_subset(
    data_root: str | Path,
    unet_dir: str | Path,
    subset: pd.DataFrame,
    prompt: str,
    output_dir: Path,
    seed: int,
    base_model: str = BASE_MODEL,
    num_inference_steps: int = 30,
    image_guidance_scale: float = 1.6,
    guidance_scale: float = 6.0,
) -> None:
    import torch
    from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
    from PIL import Image

    remaining = subset[~subset["sample_id"].map(lambda sid: (output_dir / f"{sid}.png").exists())]
    if remaining.empty:
        return
    unet = UNet2DConditionModel.from_pretrained(unet_dir, torch_dtype=torch.float16)
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        base_model, unet=unet, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    root = Path(data_root)
    for index, row in remaining.reset_index(drop=True).iterrows():
        with Image.open(root / row["pre_image"]) as image:
            pre = image.convert("RGB").resize((TRAIN_SIZE[1], TRAIN_SIZE[0]), Image.Resampling.BILINEAR)
        result = pipe(
            prompt,
            image=pre,
            num_inference_steps=num_inference_steps,
            image_guidance_scale=image_guidance_scale,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        result.save(output_dir / f"{row['sample_id']}.png")
        if (index + 1) % 25 == 0 or index == len(remaining) - 1:
            print(f"[{output_dir.name}] generated {index + 1}/{len(remaining)}", flush=True)
    del pipe, unet
    torch.cuda.empty_cache()


def evaluate_generation(
    data_root: str | Path,
    generated_dir: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    post_embedding_cache: str | Path = "outputs/features/post_image_deep_embeddings.csv",
    semantic_labels_csv: str | Path = "data/reference/semantic_labels/damage_semantic_labels.csv",
    retrieval_predictions_csv: str | Path = "outputs/experiments/retrieval_baseline/retrieval_predictions.csv",
    output_dir: str | Path = "outputs/generation/ip2p_milton/eval_test",
    split: str = "test",
    backbone: str = "dinov2_vitb14",
) -> dict:
    """Score generated scenarios on image similarity, severity and semantic consistency.

    Contrasts three candidates against observed post-disaster imagery:
    the generated image, the copied pre-image (no-change), and the retrieval
    neighbor's post image. Severity/semantic consistency use frozen-embedding
    probes trained on real post-disaster imagery from the train split."""

    import torch
    import lpips as lpips_lib
    from PIL import Image
    from skimage.metrics import structural_similarity
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .embeddings import load_backbone, load_image_tensor
    from .semantic_labels import DAMAGE_CATEGORIES

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    root = Path(data_root)
    generated_root = Path(generated_dir)

    data = load_pairs(manifest_csv, splits_csv)
    subset = data[data["split"].eq(split)].reset_index(drop=True)
    retrieval = pd.read_csv(retrieval_predictions_csv, dtype=str)
    neighbor_post = data.set_index("sample_id")["post_image"]
    retrieval_map = retrieval.set_index("sample_id")["retrieved_neighbor"].to_dict()

    lpips_model = lpips_lib.LPIPS(net="alex").to(device)
    model, input_size, embed_fn = load_backbone(backbone, device)

    def image_tensor_01(path: Path):
        with Image.open(path) as image:
            image = image.convert("RGB").resize((TRAIN_SIZE[1], TRAIN_SIZE[0]), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0

    candidates = {"generated": [], "copy_pre": [], "retrieval_post": []}
    similarity_rows = []
    embeddings = {name: [] for name in candidates}
    with torch.inference_mode():
        for _, row in subset.iterrows():
            real_post = image_tensor_01(root / row["post_image"])
            paths = {
                "generated": generated_root / f"{row['sample_id']}.png",
                "copy_pre": root / row["pre_image"],
                "retrieval_post": root / neighbor_post[retrieval_map[row["sample_id"]]],
            }
            record = {"sample_id": row["sample_id"]}
            for name, path in paths.items():
                candidate = image_tensor_01(path)
                gray_real = real_post.mean(axis=2)
                gray_candidate = candidate.mean(axis=2)
                record[f"{name}_ssim"] = float(
                    structural_similarity(gray_real, gray_candidate, data_range=1.0)
                )
                pair = torch.stack(
                    [
                        torch.from_numpy(real_post.transpose(2, 0, 1)) * 2 - 1,
                        torch.from_numpy(candidate.transpose(2, 0, 1)) * 2 - 1,
                    ]
                ).to(device)
                record[f"{name}_lpips"] = float(lpips_model(pair[0:1], pair[1:2]))
                embeddings[name].append(
                    embed_fn(model, load_image_tensor(path, input_size).unsqueeze(0).to(device))
                    .float().cpu().numpy()[0]
                )
            similarity_rows.append(record)

    similarity = pd.DataFrame(similarity_rows)
    similarity.to_csv(out_dir / "image_similarity.csv", index=False)

    # Probes trained on real post-disaster embeddings from the train split.
    post_embeddings = pd.read_csv(post_embedding_cache)
    train_data = data[data["split"].eq("train")]
    train_embed = (
        train_data[["sample_id"]].merge(post_embeddings, on="sample_id", how="left")
        .drop(columns=["sample_id"]).to_numpy(dtype=np.float32)
    )
    semantic_labels = pd.read_csv(semantic_labels_csv)

    def make_probe():
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=13),
        )

    severity_probe = make_probe()
    severity_probe.fit(train_embed, train_data["target_human_damage_perception"].to_numpy())

    results = {"split": split, "n": int(len(subset))}
    y_true = subset["target_human_damage_perception"].to_numpy()
    for name in candidates:
        matrix = np.stack(embeddings[name])
        pred = severity_probe.predict(matrix)
        results[f"{name}_severity_macro_f1"] = round(
            float(f1_score(y_true, pred, labels=list(LABEL_ORDER), average="macro", zero_division=0)), 4
        )
        results[f"{name}_ssim_mean"] = round(float(similarity[f"{name}_ssim"].mean()), 4)
        results[f"{name}_lpips_mean"] = round(float(similarity[f"{name}_lpips"].mean()), 4)

    train_labels = train_data[["sample_id"]].merge(semantic_labels, on="sample_id", how="left")
    subset_labels = subset[["sample_id"]].merge(semantic_labels, on="sample_id", how="left")
    for category in DAMAGE_CATEGORIES:
        y_train = train_labels[f"{category}_human"].fillna(0).to_numpy(dtype=int)
        y_eval = subset_labels[f"{category}_human"].fillna(0).to_numpy(dtype=int)
        if y_train.sum() < 20 or y_train.sum() > len(y_train) - 20 or y_eval.sum() < 5:
            continue
        probe = make_probe()
        probe.fit(train_embed, y_train)
        for name in candidates:
            pred = probe.predict(np.stack(embeddings[name]))
            results[f"{name}_semantic_f1_{category}"] = round(
                float(f1_score(y_eval, pred, zero_division=0)), 4
            )

    (out_dir / "generation_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def load_image_array(path: Path, size: tuple[int, int], flip: bool) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR)
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return (array * 2.0 - 1.0).transpose(2, 0, 1)
