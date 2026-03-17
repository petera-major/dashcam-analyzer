import cv2
import os
import pandas as pd
from pathlib import Path


BRIGHTNESS_MIN = 50      
BRIGHTNESS_MAX = 220     
BLUR_THRESHOLD = 80     
RAIN_THRESHOLD = 0.05   


def check_brightness(gray_frame):
    """Returns average brightness of frame (0-255)"""
    brightness = gray_frame.mean()
    if brightness < BRIGHTNESS_MIN:
        return brightness, "TOO DARK"
    elif brightness > BRIGHTNESS_MAX:
        return brightness, "OVEREXPOSED"
    else:
        return brightness, "PASS"


def check_blur(gray_frame):
    """Uses Laplacian variance — low score = blurry"""
    blur_score = cv2.Laplacian(gray_frame, cv2.CV_64F).var()
    status = "PASS" if blur_score >= BLUR_THRESHOLD else "TOO BLURRY"
    return blur_score, status


def check_rain_or_noise(gray_frame):
    """
    Detects heavy noise/rain using edge density.
    Rain creates lots of small high-frequency edges.
    """
    edges = cv2.Canny(gray_frame, 100, 200)
    edge_density = edges.mean() / 255
    status = "POSSIBLE RAIN/NOISE" if edge_density > RAIN_THRESHOLD else "PASS"
    return round(edge_density, 4), status



def analyze_frame(frame, frame_name):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    brightness, brightness_status = check_brightness(gray)
    blur_score, blur_status       = check_blur(gray)
    rain_score, rain_status       = check_rain_or_noise(gray)

    issues = [s for s in [brightness_status, blur_status, rain_status] if s != "PASS"]
    overall = "FAIL" if issues else "PASS"

    if overall == "FAIL":
        annotated = frame.copy()
        y = 50
        for issue in issues:
            cv2.putText(annotated, issue, (50, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            y += 40  
        safe_name = frame_name.replace("/", "_")
        cv2.imwrite(f"flagged_frames/{safe_name}_flagged.jpg", annotated)

    return {
        "frame":             frame_name,
        "brightness":        round(brightness, 2),
        "brightness_status": brightness_status,
        "blur_score":        round(blur_score, 2),
        "blur_status":       blur_status,
        "rain_score":        rain_score,
        "rain_status":       rain_status,
        "issues":            ", ".join(issues) if issues else "None",
        "overall":           overall,
    }



def analyze_folder(folder_path, output_csv="quality_report.csv"):
    folder = Path(folder_path)
    image_files = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

    if not image_files:
        print("No images found in folder!")
        return

    results = []
    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Could not read {img_path.name}, skipping...")
            continue
        result = analyze_frame(frame, img_path.name)
        results.append(result)
        print(f"{img_path.name} → {result['overall']} | Issues: {result['issues']}")

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)


    total   = len(df)
    passed  = len(df[df["overall"] == "PASS"])
    failed  = total - passed
    print(f"\n{'─'*40}")
    print(f"QUALITY REPORT SUMMARY")
    print(f"{'─'*40}")
    print(f"Total frames analyzed : {total}")
    print(f"Passed                : {passed} ({round(passed/total*100)}%)")
    print(f"Failed                : {failed} ({round(failed/total*100)}%)")
    print(f"Report saved to       : {output_csv}")
    print(f"{'─'*40}")



def analyze_video(video_path, sample_every=30, output_csv="quality_report.csv"):
    """
    sample_every = analyze 1 frame every N frames
    30 = roughly every 1 second at 30fps
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Could not open video!")
        return

    results = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % sample_every == 0:
            result = analyze_frame(frame, f"frame_{frame_count}")
            results.append(result)
            print(f"Frame {frame_count} → {result['overall']} | Issues: {result['issues']}")

        frame_count += 1

    cap.release()

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)

    total   = len(df)
    passed  = len(df[df["overall"] == "PASS"])
    failed  = total - passed
    print(f"\n{'─'*40}")
    print(f"QUALITY REPORT SUMMARY")
    print(f"{'─'*40}")
    print(f"Total frames sampled  : {total}")
    print(f"Passed                : {passed} ({round(passed/total*100)}%)")
    print(f"Failed                : {failed} ({round(failed/total*100)}%)")
    print(f"Report saved to       : {output_csv}")
    print(f"{'─'*40}")



if __name__ == "__main__":
    
    analyze_folder("./test_images", output_csv="quality_report_images.csv")
    analyze_video("./test_video.mp4", sample_every=30, output_csv="quality_report_video.csv")
    analyze_video("./testvid2.mp4", sample_every=30, output_csv="quality_report_day.csv")
   
    night = pd.read_csv("quality_report_video.csv")
    images = pd.read_csv("quality_report_images.csv")
    day = pd.read_csv("quality_report_day.csv")
    combined = pd.concat([night, day])
    combined.to_csv("quality_report.csv", index=False)
    print(f"Combined report: {len(combined)} total frames")