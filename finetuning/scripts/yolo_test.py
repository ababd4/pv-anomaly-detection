from ultralytics import YOLO
import matplotlib.pyplot as plt
import csv


def main():
    start_train = 59
    end_train = 72

    epochs = []
    map50_list = []
    map5095_list = []
    precision_list = []
    recall_list = []

    for train_no in range(start_train, end_train + 1):
        epoch = (train_no - start_train + 1) * 100

        weights = f"../runs/detect/train{train_no}/weights/best.pt"

        print(f"\n===== Evaluating train{train_no} ({epoch} epochs) =====")

        model = YOLO(weights)

        metrics = model.val(
            data="datasets/vertical/detect/v1/data.yaml",
            split="test",
            imgsz=640,
            batch=16,
            conf=0.001,
            verbose=False
        )

        map50 = metrics.box.map50
        map5095 = metrics.box.map
        precision = metrics.box.mp
        recall = metrics.box.mr

        epochs.append(epoch)
        map50_list.append(map50)
        map5095_list.append(map5095)
        precision_list.append(precision)
        recall_list.append(recall)

        print(f"mAP50     : {map50:.4f}")
        print(f"mAP50-95  : {map5095:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")

    # -----------------------------
    # CSV保存
    # -----------------------------
    with open("test_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "mAP50",
            "mAP50-95",
            "precision",
            "recall"
        ])

        for i in range(len(epochs)):
            writer.writerow([
                epochs[i],
                map50_list[i],
                map5095_list[i],
                precision_list[i],
                recall_list[i]
            ])

    print("Saved : test_metrics.csv")

    # =====================================================
    # ① 全部重ねたグラフ
    # =====================================================

    plt.figure(figsize=(12, 7))

    plt.plot(
        epochs,
        map50_list,
        marker="o",
        linewidth=2,
        label="mAP50"
    )

    plt.plot(
        epochs,
        map5095_list,
        marker="s",
        linewidth=2,
        label="mAP50-95"
    )

    plt.plot(
        epochs,
        precision_list,
        marker="^",
        linewidth=2,
        label="Precision"
    )

    plt.plot(
        epochs,
        recall_list,
        marker="d",
        linewidth=2,
        label="Recall"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Test Metrics vs Epoch")
    plt.xticks(epochs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "test_metrics_combined.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved : test_metrics_combined.png")

    # =====================================================
    # ② 4分割グラフ
    # =====================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8)
    )

    axes[0, 0].plot(
        epochs,
        map50_list,
        marker="o",
        color="tab:blue"
    )
    axes[0, 0].set_title("mAP50")
    axes[0, 0].grid(True)

    axes[0, 1].plot(
        epochs,
        map5095_list,
        marker="o",
        color="tab:orange"
    )
    axes[0, 1].set_title("mAP50-95")
    axes[0, 1].grid(True)

    axes[1, 0].plot(
        epochs,
        precision_list,
        marker="o",
        color="tab:green"
    )
    axes[1, 0].set_title("Precision")
    axes[1, 0].grid(True)

    axes[1, 1].plot(
        epochs,
        recall_list,
        marker="o",
        color="tab:red"
    )
    axes[1, 1].set_title("Recall")
    axes[1, 1].grid(True)

    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_xticks(epochs)

    plt.tight_layout()

    plt.savefig(
        "test_metrics_subplots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved : test_metrics_subplots.png")


if __name__ == "__main__":
    main()