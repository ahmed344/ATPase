"""Names for tissue sections, independent of the filename used to open a crop."""
from collections import defaultdict
import re


_CROP = re.compile(r"(?:(Tissue-[1-9]\d*)_)?(\d+)_(\d+)")


def crop_parts(stem):
    match = _CROP.fullmatch(stem)
    if match is None:
        raise ValueError(f"Invalid tissue crop name: {stem}")
    name, x, y = match.groups()
    return name, int(x), int(y)


def image_id(path):
    _, x, y = crop_parts(path.name.removesuffix(".ome.tiff"))
    return f"{path.parent.name}__{x}_{y}"


def tissue_order(ident):
    slide, coords = ident.rsplit("__", 1)
    _, x, y = crop_parts(coords)
    return slide, y, x


def tissue_names(ids):
    """Assign names on complete slides, independently of participant or fiber filters."""
    numbers = defaultdict(int)
    names = {}
    for ident in sorted(set(ids), key=tissue_order):
        slide = ident.rsplit("__", 1)[0]
        numbers[slide] += 1
        names[ident] = f"Tissue-{numbers[slide]}"
    return names


def slide_crops(folder, *, add_names=False):
    """Prefer the original path for legacy checkpoint signatures, accepting true aliases."""
    paths = {}
    crops = sorted(folder.glob("*.ome.tiff"))
    for path in crops:
        ident = image_id(path)
        if not path.is_file():
            raise ValueError(f"Missing crop target: {path}")
        if ident in paths and not path.samefile(paths[ident]):
            raise ValueError(f"Conflicting crops at the same origin: {path} and {paths[ident]}")
        if ident not in paths or not path.name.startswith("Tissue-"):
            paths[ident] = path
    names = tissue_names(paths)
    for path in crops:
        name, _, _ = crop_parts(path.name.removesuffix(".ome.tiff"))
        if name is not None and name != names[image_id(path)]:
            raise ValueError(f"Tissue number disagrees with slide order: {path}")
    if add_names:
        for ident, path in paths.items():
            if not path.name.startswith("Tissue-"):
                alias = path.with_name(f"{names[ident]}_{path.name}")
                try:
                    alias.symlink_to(path.name)
                except FileExistsError:
                    if not alias.samefile(path):
                        raise
    return sorted(paths.values(), key=image_id)
