# pyre-unsafe
from timeit import default_timer as timer

from opensfm import io, matching
from opensfm.dataset_base import DataSetBase


def run_dataset(data: DataSetBase) -> None:
    """Match features between image pairs."""

    images = data.images()

    start = timer()
    if data.config["incremental"]:
        ref_images = [ image for image in images if data.matches_exists(image) ]        
        cand_images = [ image for image in images if not data.matches_exists(image) ]        
        print("Incremental", ref_images, cand_images)
    else:
        ref_images = images
        cand_images = images
    if data.config["matching_limit"]:
        ref_images = sorted(ref_images)[data.config["matching_limit"] * -1 : ]
        cand_images = sorted(cand_images)[data.config["matching_limit"] * -1 : ]
        print("Incremental limited", ref_images, cand_images)
    pairs_matches, preport = matching.match_images(data, {}, ref_images, cand_images)
    matching.save_matches(data, cand_images, pairs_matches)
    matching.clear_cache()
    end = timer()
    write_report(data, preport, list(pairs_matches.keys()), end - start)


def write_report(data: DataSetBase, preport, pairs, wall_time) -> None:
    report = {
        "wall_time": wall_time,
        "num_pairs": len(pairs),
        "pairs": pairs,
    }
    report.update(preport)
    data.save_report(io.json_dumps(report), "matches.json")
