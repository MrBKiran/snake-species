---
title: Snake species identifier
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: space/space.py
license: cc-by-nc-4.0
---

Identify a snake's species from photos, with a "possibly venomous" warning.

**Not a medical tool.** After any snakebite, get emergency care whatever this app says. On a test of 9,643 snakes,
1 venomous snake in 190 got no warning even with the country given (1 in 60 without it). It warns early, so more
than 1 harmless snake in 5 gets a warning too.

The model is BioCLIP 2 with a linear head trained on Creative Commons iNaturalist photos, many of them
non-commercial, so it is for non-commercial use only. Photos you upload are processed on Hugging Face's servers.
