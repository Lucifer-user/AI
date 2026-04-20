import numpy as np
import json

class CustomKNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = []
        self.y_train = []
        
    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        
    def predict(self, x_new):
        if len(self.X_train) == 0: return None
        
        distances = []
        for i, x_train in enumerate(self.X_train):
            # Công thức tính khoảng cách Euclidean tự code
            dist = np.sqrt(np.sum((np.array(x_new) - x_train)**2))
            distances.append((dist, self.y_train[i]))
            
        # Sắp xếp khoảng cách từ thấp đến cao và lấy K láng giềng gần nhất
        distances.sort(key=lambda item: item[0])
        k_nearest = distances[:self.k]
        
        # Bầu chọn xem nhãn nào xuất hiện nhiều nhất (Trái hay Phải)
        labels = [item[1] for item in k_nearest]
        prediction = max(set(labels), key=labels.count)
        return prediction

    # Hàm lưu dữ liệu để không phải train lại mỗi lần chạy
    def save_model(self, filename="knn_data.json"):
        with open(filename, "w") as f:
            json.dump({"X": self.X_train.tolist(), "y": self.y_train.tolist()}, f)
            
    def load_model(self, filename="knn_data.json"):
        try:
            with open(filename, "r") as f:
                data = json.load(f)
                self.X_train = np.array(data["X"])
                self.y_train = np.array(data["y"])
            return True
        except:
            return False
