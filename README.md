# Federated Learning VGG16 with Flower, PyTorch, and Docker Compose

Demo này mô phỏng 1 Flower server dùng FedAvg và 4 Flower clients huấn luyện cục bộ trên CIFAR-10 IID partitions.

## Cấu trúc

```text
.
├── docker-compose.yml
├── config.yaml
├── common/
│   ├── __init__.py
│   └── config.py
├── server/
│   ├── Dockerfile
│   ├── server.py
│   └── requirements.txt
├── client/
│   ├── Dockerfile
│   ├── client.py
│   └── requirements.txt
├── model/
│   ├── __init__.py
│   └── vgg16.py
└── scripts/
    └── partition_cifar10.py
```

## Chạy local

Build và chạy toàn bộ cụm:

```bash
docker compose up --build
```

Chạy nền:

```bash
docker compose up --build -d
docker compose logs -f
```

Dọn container:

```bash
docker compose down
```

Dữ liệu CIFAR-10 và các partition nằm trong `./data`. Xóa thư mục này nếu muốn tải và chia lại dữ liệu từ đầu.

## Cấu hình

Các tham số runtime nằm trong `config.yaml` và được mount vào container tại `/app/config.yaml`.

Các key thường chỉnh:

```yaml
federated:
  num_rounds: 3
  local_epochs: 1

client:
  batch_size: 16
  max_train_batches: 20   # null để train toàn bộ partition
  max_eval_batches: 20    # null để evaluate toàn bộ partition

dataset:
  train_fraction: 0.2     # 0.2 = dùng 20% CIFAR-10 train trước khi chia IID
  test_fraction: 0.2      # 1.0 = dùng toàn bộ CIFAR-10 test

model:
  name: "vgg16"            # vgg16, alexnet, mobilenet_v1, mobilenet_v2,
                           # mobilenet_v3_small, mobilenet_v3_large
  num_classes: 10
  in_channels: 3
```

Mặc định mỗi model dùng đúng default trong source code. Các override như `classifier_hidden`, `adaptive_pool_size`, `dropout`, hoặc `width_multiplier` chỉ cần thêm vào `config.yaml` khi muốn chủ động thay đổi kiến trúc.
Tên `mobilenet` vẫn được hỗ trợ như alias của `mobilenet_v1`.

Sau khi đổi `dataset.train_fraction` hoặc `dataset.test_fraction`, chạy lại `data-init` bằng cách restart compose. Nếu muốn chắc chắn partition cũ bị xóa, xóa `./data/client_*` hoặc toàn bộ `./data`.

## Ghi chú vận hành

- `data-init` tải CIFAR-10 và chia IID thành `client_0` đến `client_3` trong thư mục local `./data`, được bind mount vào container tại `/data`.
- `data-init` build image `federated-learning-client:latest`; cả 4 client dùng chung image này thay vì build 4 image riêng.
- Các client dùng `depends_on` với `condition: service_completed_successfully` để chờ chia dữ liệu xong.
- Server có TCP healthcheck trên port `8080`; client chỉ start khi server healthy.
- Mặc định chạy CPU, batch size 16, 3 federated rounds, mỗi client train 1 local epoch mỗi round.
- Để demo chạy nhanh trên CPU, `config.yaml` đang set `dataset.train_fraction=0.2`, `dataset.test_fraction=0.2`, `client.max_train_batches=20`, và `client.max_eval_batches=20`.
- Mỗi client có `deploy.resources.limits` để mô phỏng edge node giới hạn tài nguyên.
- Trong `docker-compose.yml` có comment ví dụ GPU reservation bằng `deploy.resources.reservations.devices` cho workstation NVIDIA.
