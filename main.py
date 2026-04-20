import os

def menu():
    while True:
        print("\n=== AI GESTURE SLIDE CONTROLLER ===")
        print("1. Thu thập dữ liệu cử chỉ (data_collector.py)")
        print("2. Chạy bộ điều khiển Slide (presentation.py)")
        print("3. Thoát")
        
        choice = input("Chọn chức năng (1-3): ")
        
        if choice == '1':
            os.system("python data_collector.py")
        elif choice == '2':
            os.system("python presentation.py")
        elif choice == '3':
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng chọn từ 1-3.")

if __name__ == "__main__":
    menu()