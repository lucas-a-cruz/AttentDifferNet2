"""Official RD++ code (github.com/tientrandinh/Revisiting-Reverse-Distillation, MIT license).

Files copied unchanged except for two portability fixes: the device of the contrast
target in ``utils_train.py`` (hard-coded to CUDA) and the 64-bit seed of the simplex
noise in ``noise.py`` (the default integer is 32-bit on Windows).
"""
