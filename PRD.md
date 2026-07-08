Hockey Biomechanics Player Matcher — PRD

1. Overview
   Product Name: TBD (codename: BladeMatch)
   Vision: Upload any video of a hockey player (phone, broadcast, LiveBarn) and receive a 3D biomechanical similarity report against all current NHL skaters. No specialized hardware. No team partnerships. Pure public video + 3D reconstruction.
   Core Value Prop: "Your brother skates 70% like Quinn Hughes, 25% like Cale Makar, 5% like miscellaneous" — extracted from hours of phone footage, compared against a database of 800+ current NHL players built entirely from public clips.
   Target User: Player development coaches, skill coaches, ambitious youth players, junior/academy programs.
   Initial User: The user's little brother (U9–U15 range, filmed at local rinks).
2. Goals & Non-Goals
   Goals
   Accept any monocular video source (phone, broadcast, LiveBarn, YouTube rip)
   Reconstruct player biomechanics in metric 3D world space (meters, degrees, m/s)
   Build and maintain a database of all current NHL skaters (~800 players, updated per season)
   Output probabilistic player similarity for skating mechanics and shot mechanics
   Work regardless of camera angle (behind net, bench side, overhead, ice level)
   Normalize for player height/limb length so youth players compare fairly to NHL adults
   Non-Goals
   Real-time feedback during practice (post-session only)
   Wearable/IMU integration (Phase 2+)
   Goalie-specific analysis (skaters only for MVP)
   Clinical/medical-grade accuracy (development tool, not diagnostic)
   NHL team partnerships or proprietary tracking data (public sources only)
3. User Stories
   Table
   As a... I want to... So that...
   Youth player Upload my phone footage from last night's game See which NHL players I biomechanically resemble
   Skill coach Upload a client's 3-on-3 summer skate video Identify mechanical archetypes to guide training
   Parent Film my kid at the rink with my iPhone Track mechanical development over months
   Scout Compare two prospects' skating mechanics Objectively evaluate movement patterns beyond box scores
4. Technical Architecture
   plain
   Any video (phone, broadcast, LiveBarn)
   |
   v
   Rink Detection + Homography
   |
   v
   Player Detection & Tracking (YOLO + ByteTrack)
   |
   v
   Action Segmentation (skate / shot / crossover)
   |
   v
   3D Reconstruction (WHAM — world-grounded SMPL-X)
   |
   v
   Rink-Scale Calibration (metric: meters, degrees, m/s)
   |
   v
   3D Biomechanical Feature Extraction
   |
   v
   FAISS Similarity Matching (NHL Player Database)
   |
   v
   Results: % match report + 3D overlay visualization
5. Data Pipeline Specification
   5.1 Rink Detection & Homography
   Input: Any video frame showing ice surface
   Output: H (3x3 homography matrix), scale (pixels to meters)
   Detection targets:
   Red center line
   Blue lines (x2)
   Goal lines (x2)
   Faceoff dots (x9)
   Boards/corners (fallback)
   Algorithm:
   HSV color filtering for red/blue lines
   Probabilistic Hough Line Transform
   RANSAC to fit known rink geometry (fixed dimensions: 200x85 ft NHL)
   Compute homography from detected points to canonical rink coordinates
   Edge cases:
   Partial occlusion by players/benches: use visible subset, RANSAC handles outliers
   Ice-level camera (fewer markings visible): fallback to board-line detection + corner geometry
   Non-NHL rinks (Olympic size): detect via relative proportions, flag if dimensions don't match standard
   5.2 Player Detection & Tracking
   Input: Video frames
   Output: Bounding boxes + track IDs for target player(s)
   Algorithm:
   Primary: YOLOv8 / RT-DETR fine-tuned on hockey players (jerseys + equipment)
   Tracking: ByteTrack or OC-SORT for multi-frame consistency
   Target selection: If multiple players detected, default to player closest to center of frame (assumed subject) or user click-to-select in UI
   5.3 Action Segmentation
   Input: Tracked player bounding box sequence
   Output: Action labels per frame/clip
   Table
   Action Label Detection Criteria
   straight_skate High CoM velocity, low lateral oscillation, rhythmic leg extension
   crossover Lateral velocity spike + torso banking >15 degrees
   backward_skate CoM moving backward relative to facing direction
   wrist_shot Stick above shoulder, hip rotation >30 degrees, weight transfer forward
   slap_shot Wind-up arc >90 degrees, stick contacts ice behind puck, full body rotation
   snapshot Short wind-up (<0.3s), quick release, minimal backswing
   stationary_deke Low CoM velocity, high hand/stick movement, minimal translation
   Implementation: Heuristic classifier on 3D joint trajectories (sufficient for MVP). Future: lightweight LSTM/Transformer.
   5.4 3D Reconstruction (WHAM)
   Input: Cropped video of single player + ground plane estimate
   Output: SMPL-X parameters (body_pose, global_orient, trans, betas) per frame in metric world space
   WHAM specifics:
   Use pre-trained WHAM model (human-centric, world-grounded)
   Enforce flat ground plane = ice surface (from homography)
   Camera motion estimated jointly with human motion
   Output at 30fps (interpolate if source is lower)
   Post-processing:
   Temporal smoothing (1 Euro filter on joint positions)
   Foot contact correction (feet don't penetrate ice)
   Metric scaling: WHAM outputs in arbitrary units -> scale via homography-known rink dimensions
   5.5 Biomechanical Feature Extraction
   Skating Features (3D, metric, height-normalized):
   Table
   Feature Symbol Extraction Unit
   Stride length S_len Ankle-to-ankle at toe-off, normalized by standing height % height
   Stride frequency S_freq Gait cycle detection via ankle zero-crossings Hz
   Stride duty factor S_duty % of cycle with foot on ground %
   Knee flexion (max) K_flex True 3D angle thigh-shin degrees
   Knee flexion (min) K_ext Angle at full extension degrees
   Torso lean T_lean Pelvis-to-shoulders vector vs. vertical degrees
   Hip angle H_ang Thigh vs. vertical in sagittal plane degrees
   Ankle flexion A_flex Shin vs. foot orientation degrees
   Hip-shoulder separation X_fac Pelvis rotation - thorax rotation degrees
   CoM velocity V_com Derivative of pelvis position m/s
   CoM acceleration A_com Second derivative m/s^2
   Lateral sway L_sway Mediolateral CoM displacement amplitude m
   Crossover edge angle E_ang Ankle orientation relative to ice during crossover degrees
   Arm swing symmetry Arm_sym Left vs. right shoulder angular amplitude ratio ratio
   Shot Features (3D, metric, height-normalized):
   Table
   Feature Symbol Extraction Unit
   Hand separation H_sep Wrist-to-wrist distance / shoulder width ratio
   Stick flex depth St_flex Stick shaft curvature max / stick length ratio
   Weight transfer W_trans Back foot to front foot CoP shift %
   Release height R_hgt Bottom hand height at release / height ratio
   Puck contact duration Dwell Time stick blade moves with puck s
   Shoulder rotation Sh_rot Thorax rotation during load degrees
   Hip-shoulder separation X_shot Pelvis-thorax rotation diff at load degrees
   Follow-through angle F_thru Stick trajectory post-release degrees
   Wind-up time W_time Preparation to release duration s
   Release velocity estimate R_vel Stick tip speed at contact m/s
   Aggregation per clip:
   Mean, std, min, max for each feature
   Store as 20-dimensional vector (skating) or 15-dimensional vector (shot)
6. NHL Player Database
   6.1 Data Acquisition
   Sources (public only):
   YouTube: "[First] [Last] highlights", "[Last] goals [year]", "[Last] skating"
   TikTok / Instagram: Training clips, summer skates (scraper + API)
   LiveBarn: Summer league / junior games (user-submitted or public access)
   Twitter/X: GIFs, video clips
   Target per player: 30-100 usable clips across all action types
   6.2 Player Identity Verification
   Since clips come from random uploads, verify identity via ensemble:
   Table
   Method Weight Accuracy
   Jersey number OCR (YOLO bbox -> CRNN) 0.25 70%
   Uploader metadata parsing (title/description) 0.20 85%
   Face recognition (helmetless warm-up clips) 0.20 85%
   Audio transcription (announcer names) 0.20 75%
   Known context (team colors, rink, event) 0.15 60%
   Confidence threshold: >0.75 to include in database. <0.75 flagged for manual review.
   6.3 Database Schema
   JSON
   {
   "player_id": "quinn-hughes",
   "first_name": "Quinn",
   "last_name": "Hughes",
   "position": "D",
   "team": "VAN",
   "jersey_number": 43,
   "height_cm": 178,
   "weight_kg": 84,
   "handedness": "L",
   "vectors": {
   "skating": {
   "mean": [0.12, 0.89, 0.45],
   "std": [0.02, 0.03, 0.01],
   "clip_count": 34,
   "quality_score": 0.91
   },
   "shot_wrist": {
   "mean": [0.12, 0.67],
   "std": [0.03, 0.04],
   "clip_count": 12,
   "quality_score": 0.78
   },
   "shot_slap": {
   "mean": [0.15, 0.71],
   "std": [0.04, 0.05],
   "clip_count": 8,
   "quality_score": 0.65
   },
   "crossover": {
   "mean": [0.18, 0.82],
   "std": [0.02, 0.03],
   "clip_count": 19,
   "quality_score": 0.88
   }
   },
   "last_updated": "2026-07-01",
   "season": "2025-26"
   }
   6.4 Indexing
   Vector store: FAISS (IndexIVFFlat or IndexHNSW) for sub-millisecond nearest neighbor
   Dimension: 20 (skating) or 15 (shot)
   Distance metric: Cosine similarity (L2-normalized vectors)
   Filtering: Position-based (don't compare centers to defensemen for skating)
7. Similarity Matching Engine
   7.1 Algorithm
   plain
   Input: brother's feature vector v (20 dims, height-normalized)
   action_type = "skating" (or "shot_wrist", etc.)

8. Retrieve all player vectors for action_type from FAISS
9. Compute cosine similarity: sim(v, p_i) = (v . p_i) / (||v|| ||p_i||)
10. Convert to distance: d_i = 1 - sim(v, p_i)
11. Apply softmax to get probabilities:
    P_i = exp(-d_i / tau) / sum_j exp(-d_j / tau)
    where tau = temperature (0.1 default, tunable)
12. Return top-k players with P_i \* 100 as percentage

Output: {"Quinn Hughes": 34.2, "Cale Makar": 21.7, "Adam Fox": 18.4, ...}
7.2 Position Filtering
If input player is a forward, only compare against forward database
If defenseman, only against defensemen
Optional: include "cross-position" matches as secondary insight
7.3 Confidence Scoring
Low-confidence if input clip quality is poor (<480p, heavy occlusion, <3 seconds)
Flag if top match has low database clip count (<5 clips)
Display uncertainty alongside percentages 8. API Specification
8.1 Upload & Process
http
POST /api/v1/analyze
Content-Type: multipart/form-data

Body:
video: <file> # MP4/MOV, max 500MB
player_height_cm: int # Required for normalization
player_position: str # "F" | "D" | "C" | "LW" | "RW"
player_name: str # Optional, for labeling
action_hint: str # "auto" | "skating" | "shot" | "both"

Response (202 Accepted):
{
"job_id": "uuid",
"status": "processing",
"estimated_seconds": 120
}
8.2 Get Results
http
GET /api/v1/results/{job_id}

Response (200):
{
"status": "complete",
"input": {
"duration_seconds": 145,
"actions_detected": ["straight_skate", "crossover", "wrist_shot"],
"quality_score": 0.87
},
"results": {
"skating": {
"matches": [
{"player": "Quinn Hughes", "similarity": 0.342, "confidence": 0.91},
{"player": "Cale Makar", "similarity": 0.217, "confidence": 0.88},
{"player": "Adam Fox", "similarity": 0.184, "confidence": 0.85},
{"player": "Miro Heiskanen", "similarity": 0.156, "confidence": 0.82},
{"player": "misc", "similarity": 0.101, "confidence": 0.60}
],
"feature_breakdown": {
"stride_frequency": {"value": 1.8, "percentile": 72},
"knee_flexion": {"value": 142, "percentile": 85},
"torso_lean": {"value": 18, "percentile": 65}
}
},
"shot_wrist": {
"matches": [
{"player": "Auston Matthews", "similarity": 0.301, "confidence": 0.79},
{"player": "Steven Stamkos", "similarity": 0.245, "confidence": 0.81}
]
}
},
"3d_visualization_url": "https://.../viz/{job_id}"
}
8.3 Database Query
http
GET /api/v1/players?position=F&min_clips=10
GET /api/v1/players/{player_id}/biomechanics 9. UI/UX Specification
9.1 Upload Flow
Landing: Drag-and-drop video or paste YouTube link
Metadata: Enter player height, position, name
Processing: Progress bar with steps (detecting rink -> tracking player -> 3D reconstruction -> matching)
Results:
9.2 Results Dashboard
Skating Card:
Donut chart: top 5 NHL matches with %
Feature radar: brother vs. top match (stride freq, knee flex, torso lean, etc.)
3D skeleton overlay: side-by-side with top match (Three.js, rotateable)
"What makes you like Hughes" breakdown: specific features driving the match
Shot Card:
Same structure for shooting mechanics
Stick trajectory overlay: brother's shot arc vs. Matthews's
Timeline (Month 2+):
Upload history showing mechanical evolution
"Your stride frequency moved from 70th percentile to 85th percentile"
9.3 Export
PDF report (shareable with coaches)
JSON export (for integration with other tools)
Video overlay: original footage with 3D skeleton + feature annotations 10. Milestones & Phases
Phase 0: Proof of Concept (Weeks 1-2)
[ ] Film brother at rink (3 clips: straight skate, crossovers, wrist shot)
[ ] Build rink detector + homography (OpenCV)
[ ] Run WHAM on brother footage, verify 3D reconstruction quality
[ ] Hand-curate 5 YouTube clips each of Hughes, Makar, McDavid, Matthews
[ ] Extract 3D features, compute first similarity scores
[ ] Streamlit UI showing "% match" output
Success criteria: First meaningful similarity report for brother vs. 4 NHL players.
Phase 1: MVP (Weeks 3-6)
[ ] Automate YouTube scraper for top 50 "skill" players
[ ] Jersey number OCR + metadata verification pipeline
[ ] Action segmentation (heuristics)
[ ] Batch WHAM processing for 50 players
[ ] FAISS index + similarity API
[ ] Web UI (React): upload, results, 3D overlay
[ ] Skating mechanics only (simpler than shots)
Success criteria: Brother can upload a new clip and get skating similarity against 50 NHL players.
Phase 2: Full Database (Weeks 7-12)
[ ] Scale scraper to all 800 current NHL skaters
[ ] Quality scoring + filtering for low-confidence clips
[ ] Shot mechanics pipeline (wrist, slap, snapshot)
[ ] Position-based filtering
[ ] Historical tracking (upload same player over time)
[ ] Team/coach dashboard
Success criteria: 800-player database, both skating and shot mechanics, production UI.
Phase 3: Advanced (Months 4-6)
[ ] Mobile app (iOS/Android)
[ ] LiveBarn integration (direct API if available)
[ ] Wearable integration (IMU validation, Phase 2 consideration)
[ ] Comparative analysis (brother vs. himself 3 months ago)
[ ] Coach annotation layer (manual biomech notes overlaid) 11. Technical Stack
Table
Layer Technology Rationale
Backend Python 3.11, FastAPI CV/ML ecosystem, async API
3D Reconstruction WHAM (pre-trained) World-grounded, metric output, flat ground plane
Pose/Detection YOLOv8, RTMPose Fast, accurate, hockey-tunable
Rink Detection OpenCV, LSD Standard, fast line detection
Tracking ByteTrack Robust multi-frame tracking
Vector DB FAISS GPU-accelerated nearest neighbor
Database PostgreSQL + pgvector Player metadata + vector storage
Frontend React, Three.js 3D skeleton visualization
Video Processing FFmpeg, OpenCV Standard, fast
Cloud AWS/GCP (GPU instances) V100/A100 for WHAM inference
Container Docker Reproducible pipeline 12. Risks & Mitigations
Table
Risk Severity Mitigation
WHAM fails on hockey equipment High Fine-tune on hockey-specific dataset; use synthetic data if needed. Fallback to 2D pose + heuristics if 3D fails.
Public video quality too poor for 800 players High Start with top 150 players (most content). Quality-score and weight by confidence. Accept sparse data for depth players.
YouTube ToS / copyright on scraper High Use YouTube API for metadata + thumbnails. Video download via yt-dlp for analysis only (fair use research?). Consult legal.
Rink detection fails on non-standard rinks Medium Support Olympic (200x100 ft) and NHL (200x85 ft). Auto-detect via proportions. Flag non-standard rinks.
Youth vs. adult biomechanics not comparable Medium Aggressive height/limb-length normalization. Frame as "mechanical style" not "performance level."
Processing cost (GPU hours for 800 players) Medium Batch process overnight. Start with 100 players. Use spot instances.
Similarity % feels arbitrary to users Low Show feature-level breakdown: "You match Hughes because your crossover edge angle is 89th percentile." 13. Open Questions
Legal: Does analyzing publicly uploaded player videos for biomechanical features constitute fair use? Need legal review before commercialization.
Data freshness: How often to re-scrape and re-process? Per season? Per month?
Goalies: Exclude entirely or include as separate category? Goalie movement is fundamentally different.
Women's hockey: Expand to PWHL/NCAA women? Same pipeline applies, different database.
Monetization: B2C subscription, B2B team license, or freemium? Decision deferred to post-MVP. 14. Appendix: Key Dimensions & Constants
Table
Parameter Value Source
NHL rink length 200 ft (60.96 m) Standard
NHL rink width 85 ft (25.91 m) Standard
Blue line to center 25 ft (7.62 m) Standard
Goal line to end boards 11 ft (3.35 m) Standard
WHAM output FPS 30 Configurable
SMPL-X joints 24 body + 10 hand Model spec
Feature vector dim (skating) 20 Project-defined
Feature vector dim (shot) 15 Project-defined
FAISS index type IndexHNSWFlat For 800 vectors, fast enough
Similarity temperature tau 0.1 Tunable
Document Version: 1.0
Last Updated: 2026-07-07
Owner: Bowen / isonome
Status: Draft — ready for coding agent implementation
