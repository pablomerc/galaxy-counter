"""Per-survey normalization constants (mean, std) applied after preprocessing.

Every image the models see is ``(preprocess(image) - mean) / std`` with the
(mean, std) pair below. Keys:

- ``hsc``, ``legacy``: 48x48 crops after ``preprocess_image_v2``.
- ``legacy_zoom``: 48x48 Legacy crops after ``zoom_legacy_image`` (the variant
  the neighbours pipeline uses for Legacy images).
- ``hsc96``, ``legacy96``, ``legacy96_zoom``: the same for 96x96 crops.

For a new dataset, measure these on a few thousand preprocessed images (see
``docs/adapting_to_new_data.md``) and pass your own dict wherever a
``norm_dict`` argument is accepted.
"""

NORM_DICT = {
    'hsc': [0.022, 0.05],
    'legacy': [0.023, 0.063],
    'legacy_zoom': [0.045, 0.078],
    'hsc96': [0.00897, 0.0312],
    'legacy96': [0.0108, 0.050],
    'legacy96_zoom': [0.0173, 0.053],
    # 'hsc64': [0.022, 0.05], # TODO: actually measure these (for now using 48x48 stats)
    # 'legacy64': [0.023, 0.063],
    # 'legacy64_zoom': [0.045, 0.078],
}

# Note: for now the 48x48 stats are used for 64x64 images (TODO: actually measure these)



# === SUMMARY ===
# Before zoom - Mean: 0.024447, Std: 0.065834
# After zoom  - Mean: 0.044522, Std: 0.077894
# Mean change: 0.020075
# Std change:  0.012059

# For 96x96 images - based on 10k examples '/data/vision/billf/scratch/pablomer/legacysurvey_hsc/data/preprocessed_hsc_legacy_laptop.h5'
# 'hsc96': [0.00897, 0.0312]
# 'legacy96': [0.0108, 0.050]
# 'legacy96_zoom': [0.0173, 0.053]

#Maybe should change to per channel normalization
# === BEFORE ZOOM ===
# HSC Images 96x96 Mean (per channel): [0.004292047116905451, 0.007768720388412476, 0.010728799737989902, 0.013123715296387672]
# HSC Images 96x96 Std (per channel): [0.01780957169830799, 0.027371028438210487, 0.03468557074666023, 0.03976300731301308]
# Legacy Images 96x96 Mean (per channel): [0.005523075349628925, 0.009824461303651333, 0.013055658899247646, 0.014965437352657318]
# Legacy Images 96x96 Std (per channel): [0.026880666613578796, 0.0409843772649765, 0.053803086280822754, 0.06831938773393631]

# === AFTER ZOOM ===
# Legacy Images 96x96 (zoomed) Mean (per channel): [0.008737790398299694, 0.01580115407705307, 0.020881297066807747, 0.02388158068060875]
# Legacy Images 96x96 (zoomed) Std (per channel): [0.030721960589289665, 0.04676024243235588, 0.05805562436580658, 0.06820148229598999]


# For lenses
# lense_indices = [3199, 3298, 4368, 4556, 8357, 9503, 19076, 20869, 26247, 40506, 51839, 53037, 60565, 60980, 64245, 72326, 74053, 77857, 99695]


