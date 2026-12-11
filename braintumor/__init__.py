"""Hierarchical brain tumor classification from Canny edge images.

Implementation of:
    Ha Anh Vu and Szilárd Vajda,
    "Advancing Brain Tumor Diagnosis: A Hybrid Approach Using Edge Detection
    and Deep Learning", Pattern Recognition (ICPR 2024), Lecture Notes in
    Computer Science, pp. 226-241, Springer Nature Switzerland, 2025.
    https://doi.org/10.1007/978-3-031-78201-5_15
"""

__version__ = "1.0.0"

# Label convention of the Figshare dataset (cjdata.label): 1, 2, 3.
# Internally we use 0-based indices in the order below.
CLASS_NAMES = ("meningioma", "glioma", "pituitary")
MENINGIOMA, GLIOMA, PITUITARY = 0, 1, 2

# Display order used in the paper's tables and confusion matrices.
DISPLAY_ORDER = (GLIOMA, MENINGIOMA, PITUITARY)
