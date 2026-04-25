import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2_LSKA+DSConv1.yaml')
    model.load('yolo11s.pt') # loading pretrain weights
    model.train(data='data/NEU-DET.yaml',
                cache=False,
                #hsv_h=0.03,
                #hsv_s=0.8,
                #hsv_v=0.5,
                imgsz=640,
                close_mosaic=20,
                epochs=200,
                batch=4,
                workers=0,
                device='0',
                optimizer='SGD', # using SGD
                # resume='', # last.pt path
                # amp=False # close amp
                # fraction=0.2,
                project='runs/train',
                name='mix0326update-s-C3k2_LSKA+DSConv1+ATFL-4',
                )