# Planted issues

These errors are inserted on purpose by `scripts/make_synthetic.py` so that `qa check` has something to find.

- img_001.jpg: face box extends outside the image (out_of_bounds)
- img_002.jpg: mask box with negative x (out_of_bounds)
- img_003.jpg / img_004.jpg: zero-width / zero-height box (zero_size)
- img_005.jpg: exact duplicate box; img_006.jpg: near-duplicate box (duplicate)
- img_007.jpg: empty YOLO label file, no COCO annotations (empty_label / unannotated_image)
- img_008.jpg: YOLO label file missing (missing_label)
- img_009.jpg: malformed YOLO line + unknown class id 7 (malformed_line / unknown_class)
- labels/img_999.txt: label file without an image (orphan_label)
