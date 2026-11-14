from pathlib import Path


def save_png(pix_or_img, assets: Path | None, name: str) -> str | None:
    """Lossless crop for citations / later VLM. Returns the path relative to the output dir."""
    if assets is None:
        return None
    assets.mkdir(parents=True, exist_ok=True)
    pix_or_img.save(assets / name)
    return f"{assets.name}/{name}"
