"""
Week 4 degradation score: image-level cues (cues.py), their fitted combination (scorer.py), labelled data and
the mask correction (data.py). See README "Degradation-aware masking (Week 4)".

    from degscore import compute_cues, load_model, sequence_score, correct_mask
    model = load_model(cache_root)                                  # results/degscore_model.json
    deg = sequence_score(cache_root, "sintel", "alley_1", model["scorers"]["full"])   # (S,H,W) P(degraded)
    mask = correct_mask(z["dyn_mask_stage1"], deg, model["tau"]["full"]["vggt4d:dyn_mask_stage1"])
"""
from degscore.cues import CUES, DEFAULT_WINDOW, compute_cues
from degscore.data import correct_mask, cue_path, labelled_sequences, load_cues, sequence_score
from degscore.scorer import DegradationScorer, load_model, variant_names

__all__ = ["CUES", "DEFAULT_WINDOW", "compute_cues", "correct_mask", "cue_path", "labelled_sequences",
           "load_cues", "sequence_score", "DegradationScorer", "load_model", "variant_names"]
