import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('3up.pt')
    model.predict(source='dataset/bvn/images/test_Level_1',
                  imgsz=640,
                  device='0',
                  save=True
                  )

