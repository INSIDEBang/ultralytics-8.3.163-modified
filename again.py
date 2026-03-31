from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"C:\Users\INSIDEBang\Projects\FruitRecognition\runs\detect\v11n_EMA\weights\last.pt")
    model.train(resume=True)
