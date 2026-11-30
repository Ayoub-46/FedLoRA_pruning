"""Post-training pruning defenses for backdoor experiments.

Import implementations from pruning_baselines, block_defenses, ims_vit,
pure_heads, and trigger_aware. Shared reversible masks live in channel_masks.
FP/ANP/IMS/PURE fit and select on clean data. Trigger-aware pruning explicitly
uses known-trigger copies as well. Final evaluation freezes development choices.
"""
