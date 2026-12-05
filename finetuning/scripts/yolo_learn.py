'''
yolo26n.pt(元モデル)を学習させるプログラム
~.yaml : データセットやクラス数、クラスラベルを設定するファイル
'''

from ultralytics import YOLO

def main():
    a = 62
    weights = f"../runs/detect/train{a}/weights/best.pt"


    for i in range(9):
        print(f"Train Stage {i + 1}")

        model = YOLO(weights)

        model.train(
            data='datasets/vertical/detect/v1/data.yaml',
            epochs=100,
            batch=10,
            device=0,
            workers=4,
        )

        weights = f"../runs/detect/train{a + i + 1}/weights/best.pt"


if __name__ == "__main__":
    main()