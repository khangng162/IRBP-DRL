# IRBP-DRL

Học tăng cường sâu cho bài toán xếp thùng 3D trực tuyến với vật thể bất quy tắc (dự án nhóm).

Mô hình: PointNet (đám mây điểm vật thể) + CNN (bản đồ độ cao thùng chứa) + Transformer, huấn luyện bằng Double DQN. Mô phỏng bằng PyBullet.

## Kết quả (1000 lượt thử nghiệm)

| Bộ dữ liệu | Tỷ lệ lấp đầy trung bình |
|---|---|
| Blockout | 69.63% |
| Kitchen | 30.98% |

## Chạy

Cần PyTorch và các gói trong `requirements.txt`. Bộ dữ liệu không kèm theo, đặt đường dẫn ở `irregular_data_path` trong `cfg/irregular_dqn_height.yaml`.

```
pip install -r requirements.txt
python ts_train.py --config cfg/irregular_dqn_height.yaml
python ts_test.py --config cfg/irregular_dqn_height.yaml --ckp <model.pth>
```

Thư mục `tianshou/` là bản sao của thư viện [Tianshou](https://github.com/thu-ml/tianshou) 0.5.0 (giấy phép MIT).
