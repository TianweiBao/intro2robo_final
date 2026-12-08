# Labeled RGB vision evaluation

Configuration: candidate_physical_wrist (`03abb79c26ba`)
Split: validation; pending images skipped: 0

White crosses show labeled opening centers; lines show matched centroid errors.
Whole visible colored tube material is foreground; unrelated colored clutter is background. Color centroids are not opening centers.
Centers are scored only when independently labeled and matched; read alongside region recall.

## physical

Images: 12; matched/expected regions: 15/15
Missed regions: 0; extra detections: 0
Region precision/recall: 1.000 / 1.000
Mean/p95 center error: n/a / n/a px
Center samples/labeled targets: 0/0
Requested region matched/expected: 0/0
Requested region mean/p95 center error: n/a / n/a px
Search-required images: 0
Visibility counts: {'visible': 15, 'partial': 0, 'occluded': 0, 'outside': 0, 'absent': 21}
Side mappings: {'correct': 0, 'safe_invalid': 0, 'wrong_valid': 0}

| Color | Pixel precision | Pixel recall | IoU |
|---|---:|---:|---:|
| red | 0.963 | 0.891 | 0.861 |
| green | 0.943 | 0.942 | 0.892 |
| blue | 0.928 | 0.932 | 0.869 |

## Coverage by source/camera/pose/split

| Group | Images | Matched / expected | Extra | Mean center error (px) | Search required |
|---|---:|---:|---:|---:|---:|
| physical/wrist/manual/validation | 12 | 15 / 15 | 0 | n/a | 0 |

Capture failures logged in manifest: 0
Generated simulation labels require review before being marked reviewed.

Negative images: 6; negatives with false detections: 0.

| Color | F1 | Non-target pixel FP rate |
|---|---:|---:|
| red | 0.926 | 0.000 |
| green | 0.943 | 0.000 |
| blue | 0.930 | 0.000 |

## Same-image comparison with baseline

| Source/color | Baseline F1 | Candidate F1 | Baseline IoU | Candidate IoU |
|---|---:|---:|---:|---:|
| physical/red | 0.681 | 0.926 | 0.517 | 0.861 |
| physical/green | 0.939 | 0.943 | 0.885 | 0.892 |
| physical/blue | 0.728 | 0.930 | 0.573 | 0.869 |
