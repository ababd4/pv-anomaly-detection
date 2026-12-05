import cv2
import os
import time
import matplotlib.pyplot as plt
from ultralytics import YOLO

# GPU処理の時間計測を正確にするため
try:
    import torch

    def sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

except ImportError:
    def sync_cuda():
        pass


# ==========================================
# 1. 設定エリア
# ==========================================
COLOR_MAP = {
    'normal': (0, 255, 0),     # 緑
    'cluster': (255, 0, 0),    # 青
    'crack': (0, 255, 255),    # 黄色
    'hot': (0, 0, 255)         # 赤
}

video_path = "../video/ES_2026_2_2_forTest.mp4"
output_path = "saved_video/vertical/det_v2_test.mp4"

# グラフの保存先
graph_output_path = "processing_time_per_100frames.png"

# 何フレームごとに時間を記録するか
MEASURE_INTERVAL = 100


# ==========================================
# 2. モデルの読み込み
# ==========================================
print("モデルを読み込んでいます...")
det_model = YOLO("models/vertical/detect/v2_242526_e300.pt")
cls_model = YOLO("models/vertical/classify/v5_300epoch.pt")


# ==========================================
# 3. 動画の読み込みと出力設定
# ==========================================
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("動画を開けませんでした。video_pathを確認してください。")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS: {fps}")
print(f"解像度: {width} x {height}")
print(f"総フレーム数: {total_frames}")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

if not out.isOpened():
    print("出力動画を作成できませんでした。output_pathやコーデックを確認してください。")
    cap.release()
    exit()


frame_count = 0
previous_detections = []


# ==========================================
# 4. 時間計測用の変数
# ==========================================
time_records = []        # 100フレームごとの処理時間
frame_records = []       # 何フレーム目まで処理したか
fps_records = []         # 100フレーム区間の処理FPS

sync_cuda()
total_start_time = time.perf_counter()
block_start_time = time.perf_counter()


# ==========================================
# 5. 推論と描画のループ
# ==========================================
print("動画の処理を開始します。しばらくお待ちください...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3フレームに1回だけ推論を実行
    if frame_count % 1 == 0:
        current_detections = []

        det_results = det_model(
            frame,
            device=0,
            verbose=False
        )

        for result in det_results:
            boxes = result.boxes
            crops = []
            coords = []

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                # 念のため座標を画像範囲内に収める
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                h, w = crop.shape[:2]
                if h < 10 or w < 10:
                    continue

                crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)

                crops.append(crop)
                coords.append((x1, y1, x2, y2))

            if len(crops) > 0:

                # 画像分類モデルを使って判定
                cls_results = cls_model(
                    crops,
                    verbose=False,
                    device=0
                )
                #print(cls_model.model.transforms)

                for coord, res in zip(coords, cls_results):
                    # 画面下部1/4に補正
                    x1, y1, x2, y2 = coord
                    probs = res.probs.data.cpu().numpy().copy()
                    y_center = (y1 + y2) / 2

                    cluster_idx = [k for k, v in cls_model.names.items() if v == "cluster"][0]
                    if y_center > height * 0.75:
                        probs[cluster_idx] *= 0.5

                    top1_idx = probs.argmax()
                    class_name = cls_model.names[top1_idx]

                    color = COLOR_MAP.get(
                        class_name,
                        (255, 255, 255)
                    )

                    current_detections.append(
                        (*coord, color)
                    )

        previous_detections = current_detections

    # 保持している結果を使って描画
    for det in previous_detections:
        x1, y1, x2, y2, color = det
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # 描画済みのフレームを出力用動画に書き込み
    out.write(frame)

    frame_count += 1

    # ==========================================
    # 100フレームごとの時間計測
    # ==========================================
    if frame_count % MEASURE_INTERVAL == 0:
        sync_cuda()
        block_end_time = time.perf_counter()

        block_time = block_end_time - block_start_time
        block_fps = MEASURE_INTERVAL / block_time

        time_records.append(block_time)
        frame_records.append(frame_count)
        fps_records.append(block_fps)

        print(
            f"{frame_count} フレーム目まで処理完了 | "
            f"直近{MEASURE_INTERVAL}フレーム: {block_time:.2f} 秒 | "
            f"処理FPS: {block_fps:.2f}"
        )

        block_start_time = time.perf_counter()


# ==========================================
# 6. 後処理
# ==========================================
sync_cuda()
total_end_time = time.perf_counter()
total_time = total_end_time - total_start_time

cap.release()
out.release()
cv2.destroyAllWindows()


# ==========================================
# 7. グラフ作成
# ==========================================
if len(time_records) > 0:
    plt.figure(figsize=(10, 6))

    plt.plot(
        frame_records,
        time_records,
        marker='o'
    )

    plt.xlabel("Processed frame")
    plt.ylabel(f"Processing time per {MEASURE_INTERVAL} frames [sec]")
    plt.title(f"Processing time per {MEASURE_INTERVAL} frames")
    plt.grid(True)

    plt.savefig(graph_output_path)
    plt.show()

    print(f"\n処理時間グラフを保存しました: {graph_output_path}")

else:
    print("100フレーム未満のため、グラフは作成されませんでした。")


# ==========================================
# 8. 結果表示
# ==========================================
average_fps = frame_count / total_time if total_time > 0 else 0

print(f"\n✅ 処理が完了しました！")
print(f"結果動画: {output_path}")
print(f"処理フレーム数: {frame_count}")
print(f"総処理時間: {total_time:.2f} 秒")
print(f"平均処理FPS: {average_fps:.2f} fps")