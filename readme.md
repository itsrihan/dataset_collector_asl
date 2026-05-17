run collector.py to start creating dataset

write the phrases you want to create dataset for in phrases.json 

dataset will be created in dataset/phrases

change countdown in collector.py accordingly 

install req.txt 

## feature schema

- Hands: 2 hands * 21 landmarks * 3 = 126
- Pose: 6 landmarks * 4 = 24
- Face: 15 landmarks * 3 = 45
- Total FEATURES_PER_FRAME = 195

## Current collection behavior

- FRAMES = 35
- Countdown = Customisable
- Saves sequences to dataset/phrases/<phrase>/<index>.npy
- Expected saved shape = (35, 195)

## MediaPipe runtime settings

- Hands: max_num_hands=2, detection/tracking confidence=0.7
- Pose: model_complexity=1, smooth_landmarks=True, segmentation disabled
- Face mesh: max_num_faces=1, refine_landmarks=False, confidence=0.7

## Why this exists

This single config file prevents mismatch bugs between:
- data collection
- feature extraction
- drawing/debug visuals
- training/inference expectations
