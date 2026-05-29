# Dataset Optimization & Cloud-Bridge Pipeline

## Problem Statement

The original **Driver Monitoring Dataset (DMD)** has a total size of approximately **25 TB**, making it impractical for direct download, storage, and processing in typical academic or research environments.

A significant portion of this dataset contains **redundant or out-of-scope data**, including:
- Depth streams
- Hand-focused videos
- Full-body camera views
- Excessively high video resolutions

These data modalities are unnecessary for the project’s objective, which focuses exclusively on **facial visual states and driver behavior analysis**.

---

## Proposed Solution

To overcome these limitations, a **Python-Based Cloud-Bridge Processing Pipeline** was developed and executed within **Google Colab**.  
This approach enables **remote filtering, transcoding, and compression** of the dataset before any local download occurs.

By processing data in the cloud and retaining only relevant streams, the dataset size was reduced from **25 TB to less than 15 GB**, making it feasible for local experimentation and model development.

---

## 1. Project Context

The **Driver Monitoring Dataset (DMD)** is widely used for research in:
- Driver behavior analysis
- Fatigue and drowsiness detection
- Facial expression and gaze estimation

However, downloading and processing the full dataset is infeasible due to:
- Extreme storage requirements
- Long transfer times
- High infrastructure cost

### Project Scope

This project targets:
- **Facial behavior**
- **Visual driver states**

Therefore, only the following video streams are required:
- `rgb_face`
- `ir_face`

All other modalities (depth, hands, body views) are excluded.

Additionally, the original video quality exceeds the requirements for facial feature extraction. Controlled downscaling and compression provide substantial efficiency gains without degrading model performance.

---

## Dataset Optimization Overview

| Feature | Original Dataset | Optimized Dataset |
|---------------|-----------------------------|------------------------------|
| **Total Size** | ~25,000 GB | **< 15 GB** |
| **Resolution** | Raw / High Bitrate | **720p (H.264)** |
| **Modalities** | Body, Hands, Depth, Face | **Face Only (RGB + IR)** |
| **Infrastructure** | Enterprise-Grade Storage | **Standard Workstation** |

---

## 2. Preliminary Mini-Sample Analysis

Before full-scale processing, a **mini-sample** of the dataset was analyzed to:

- Identify irrelevant data streams
- Verify annotation dependencies
- Determine optimal compression parameters
- Validate directory structure preservation

### Key Findings
- Over **90% of video files** were unrelated to facial analysis
- Face-focused streams retained sufficient detail at **720p**
- JSON annotations remained valid after stream filtering

This analysis directly informed the final pipeline design.

---

## 3. Methodology | Cloud-Bridge Architecture

The **Cloud-Bridge Method** leverages Google Colab as a high-bandwidth, temporary processing environment.

Instead of transferring 25 TB to local hardware:
1. Data patches are processed in cloud storage
2. Only optimized outputs are downloaded locally

This design ensures:
- Disk quotas are never exceeded
- No long-term cloud storage is required
- The workflow remains fully automated

---

## 4. Processing Pipeline Breakdown

The pipeline is divided into **six deterministic stages**:

### 1. Environment Sanitization
- Clears all temporary directories (`Extracted`, `Output`)
- Prevents disk overflow between batches

### 2. Streamlined Ingestion
- Uses `wget -c` to download dataset patches
- Enables resume-safe downloads

### 3. Selective Extraction
- Extracts only:
  - `.json` annotation files
  - `.mp4` video streams
- Ignores unnecessary assets immediately

### 4. FFmpeg-Based Transcoding
- **Scaling:** Downscales video height to 720p
- **Codec:** H.264 (`libx264`)
- **Compression:** Constant Rate Factor (CRF = 28)
- **Audio Removal:** Audio tracks stripped (`-an`)

### 5. Dynamic Cleanup
- Deletes original archives and extracted files immediately after processing
- Frees multiple gigabytes per batch

### 6. Final Packaging
- Consolidates processed outputs
- Compresses into a single `.zip`
- Triggers browser-based download

---

## 5. Cloud-Bridge Processing Script

```python
import os
import shutil
import tarfile
import subprocess
from datetime import datetime
from google.colab import files

def timestamp():
    return f"[{datetime.now().strftime('%H:%M:%S')}] "

def process_batch(urls, keywords):
    output_root = "Output"
    extract_path = "Extracted"

    # [1] Environment Sanitization
    if os.path.exists(output_root):
        shutil.rmtree(output_root)
    if os.path.exists(extract_path):
        shutil.rmtree(extract_path)
    os.makedirs(output_root)

    for i, url in enumerate(urls, start=1):
        print(f"Patch {i}/{len(urls)}")
        patch_folder = f"Patch_{i}"
        tar_filename = f"patch_{i}.tar.gz"

        # [2] Download Patch
        print(f"\t{timestamp()}Downloading patch...")
        subprocess.run(["wget", "-q", "-c", "-O", tar_filename, url])

        # [3] Extract Patch
        print(f"\t{timestamp()}Extracting patch...")
        os.makedirs(extract_path, exist_ok=True)
        try:
            with tarfile.open(tar_filename, "r:gz") as tar:
                tar.extractall(path=extract_path)
        except Exception as e:
            print(f"\t{timestamp()}Extraction failed: {e}")
            continue

        # [4] Filter & Compress
        for root, _, files_list in os.walk(extract_path):
            for file in files_list:
                src_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, extract_path)
                dest_dir = os.path.join(output_root, patch_folder, rel_path)

                # JSON Annotations
                if file.endswith(".json"):
                    os.makedirs(dest_dir, exist_ok=True)
                    shutil.copy(src_path, os.path.join(dest_dir, file))

                # Target Video Streams
                elif file.lower().endswith(".mp4"):
                    if any(k in file.lower() for k in keywords):
                        os.makedirs(dest_dir, exist_ok=True)
                        out_video = os.path.join(
                            dest_dir, f"{file.rsplit('.',1)[0]}_720p.mp4"
                        )

                        print(f"\t\t{timestamp()}Compressing: {file}")
                        subprocess.run([
                            "ffmpeg", "-i", src_path,
                            "-vf", "scale=-1:720",
                            "-an",
                            "-vcodec", "libx264",
                            "-crf", "28",
                            "-preset", "faster",
                            out_video,
                            "-y"
                        ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        # [5] Cleanup
        print(f"\t{timestamp()}Cleaning temporary files...")
        os.remove(tar_filename)
        shutil.rmtree(extract_path)
        print("-" * 60)

    # [6] Final Packaging
    print(f"\n{timestamp()}Creating final ZIP...")
    subprocess.run(["zip", "-r", "-q", "DMS_Dataset.zip", output_root])
    files.download("DMS_Dataset.zip")
    print(f"\n{timestamp()}Processing completed.")

URLs = [
    "<patch_1_url>",
    "<patch_2_url>",
    ...
    "<patch_n_url>"
]

process_batch(URLs, keywords=["rgb_face", "ir_face"])
```

---

## 6. FFmpeg Parameter Explanation

The following table details the FFmpeg parameters used in the transcoding stage of the Cloud-Bridge pipeline.  
Each option was selected to balance **compression efficiency**, **visual fidelity**, and **compatibility with computer vision workflows**.

| Parameter | Category | Technical Explanation |
|------------------|---------------------------|------------------------------------------------------|
| `ffmpeg` | Execution Binary | Invokes the FFmpeg multimedia framework for video decoding and encoding operations. |
| `-i <input>` | Input Definition | Specifies the source video file path extracted from the dataset patch. |
| `-vf scale=-1:720` | Video Filter | Resizes the video to a height of **720 pixels** while preserving the original aspect ratio. This resolution retains sufficient facial detail for landmark detection and expression analysis. |
| `-an` | Audio Handling | Removes all audio streams, reducing file size and eliminating unnecessary data for vision-only tasks. |
| `-vcodec libx264` | Video Codec | Encodes the output using **H.264 (AVC)**, ensuring high compression efficiency and broad compatibility with OpenCV, PyTorch, and TensorFlow pipelines. |
| `-crf 28` | Quality Control | Sets the Constant Rate Factor to **28**, providing an optimal trade-off between storage reduction and facial feature preservation. |
| `-preset faster` | Encoding Speed | Prioritizes encoding speed over maximum compression efficiency, which is suitable for large-scale batch processing. |
| `<output>.mp4` | Output Target | Defines the destination path and filename for the optimized video stream. |
| `-y` | Overwrite Flag | Forces overwriting of existing files to prevent interactive interruptions during automation. |

---

## 7. Pipeline Output Example

The following console output illustrates a real execution sequence for a single dataset patch, demonstrating download, extraction, transcoding, and cleanup stages:

```
Patch 3/3
    [07:52:33] Downloading Patch...
    [08:00:58] Extracting Patch...
        [08:03:33] Compressing: gZ_37_s4_2019-04-03T15;40;42+02;00_rgb_face.mp4
        [08:13:28] Compressing: gZ_37_s4_2019-04-03T15;40;42+02;00_ir_face.mp4
        [08:20:41] Compressing: gZ_37_s3_2019-04-29T12;10;11+02;00_rgb_face.mp4
        [08:21:56] Compressing: gZ_37_s3_2019-04-29T12;10;11+02;00_ir_face.mp4
        [08:22:57] Compressing: gZ_37_s2_2019-04-08T15;45;15+02;00_ir_face.mp4
        [08:28:59] Compressing: gZ_37_s2_2019-04-08T15;45;15+02;00_rgb_face.mp4
        [08:37:16] Compressing: gZ_37_s1_2019-04-08T15;56;41+02;00_ir_face.mp4
        [08:41:45] Compressing: gZ_37_s1_2019-04-08T15;56;41+02;00_rgb_face.mp4
    [08:47:52] Cleaning Up Temporary Files...
    [08:47:54] Zipping Final Package...
    [08:48:15] Process Completed.
```

---

## 8. Key Results & Performance Impact

- **Stream Reduction:** Successfully isolated `rgb_face` and `ir_face` streams, eliminating approximately **90%** of the original video content.
- **Storage Compression:** Achieved an effective reduction ratio of nearly **2,500:1**, transforming a 25 TB dataset into a sub-10 GB package.
- **Annotation Integrity:** Preserved all JSON metadata and directory hierarchy, ensuring seamless compatibility with existing data loaders.
- **Processing Efficiency:** Reduced dataset ingestion time from multiple weeks to **a few hours** using cloud-based preprocessing.

---

## 9. Conclusion

The Cloud-Bridge pipeline demonstrates an effective engineering solution for handling ultra-large-scale datasets under constrained resources.  
By offloading filtering and transcoding to a temporary cloud environment, the workflow eliminates the need for enterprise-grade storage while preserving all task-relevant features.

The resulting optimized dataset is:
- Compact
- Structurally consistent
- Task-specific
- Immediately usable for facial behavior and driver monitoring models

This approach enables rapid experimentation, reproducibility, and scalable dataset management for academic and applied research.

---

#### Concept proposed by **Arwa El-Olimy**.

---