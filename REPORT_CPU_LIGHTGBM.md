# Bao cao ngan - Phuong an CPU LightGBM tren AWS

Trong lab nay, em su dung phuong an du phong CPU voi instance `r5.2xlarge` thay cho GPU `g4dn.xlarge` vi tai khoan AWS moi/Free Tier thuong chua duoc cap quota GPU.
Ha tang duoc trien khai bang Terraform tren AWS, gom VPC, Bastion Host, private compute node, NAT Gateway va ALB; compute node chay benchmark LightGBM tren bo du lieu Credit Card Fraud Detection.
Dataset co 284,807 dong va 30 dac trung, duoc chia thanh 227,845 dong train va 56,962 dong test.
Thoi gian load du lieu la 1.662 giay, thoi gian training LightGBM la 1.382 giay, va tong thoi gian chay benchmark la 3.280 giay.
Mo hinh dat AUC-ROC 0.975399, cho thay kha nang phan biet giao dich gian lan va binh thuong rat tot.
Accuracy dat 0.994909, recall dat 0.897959, F1-score dat 0.377682 va precision dat 0.239130.
Do dataset bi mat can bang manh, precision va F1-score thap hon accuracy, nen AUC-ROC va recall la cac metric quan trong hon de danh gia bai toan fraud detection.
Inference cho 1 dong mat 1.102 ms, va throughput tren batch 1000 dong dat khoang 690,844 dong/giay.
Ket qua cho thay phuong an CPU `r5.2xlarge` du kha thi cho benchmark Machine Learning truyen thong, chi khac voi phuong an GPU la khong phuc vu LLM bang vLLM/OpenAI-compatible endpoint.
