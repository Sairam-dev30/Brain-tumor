# 🧠 Brain Tumor MRI Image Classification

This project classifies brain MRI images into 4 categories:  
- Glioma  
- Meningioma  
- Pituitary  
- No Tumor  

---

## 📂 Dataset

The dataset used for this project can be downloaded from Google Drive:  
[Download Dataset](https://drive.google.com/drive/folders/1AyiRhEi7zwzcWT-HnQcYvft8ojucxyIH?usp=drive_link)

After downloading, place the zip file in the project root and run:

```bash
python dataset_split.py
```

This will extract and split into `dataset/train`, `dataset/val`, `dataset/test` folders automatically.

---

## 🚀 Tech Stack

- Python  
- TensorFlow / Keras  
- Transfer Learning (EfficientNet, MobileNet, ResNet)  
- Streamlit for deployment  

---

## 📌 Workflow

1. Split the dataset  
   ```bash
   python dataset_split.py
   ```

2. Train model  
   ```bash
   python train.py --dataset_dir dataset --out_dir outputs --model_type transfer --base_model efficientnet --img_size 224 --batch_size 8 --epochs 25
   ```

3. Evaluate  
   ```bash
   python evaluate.py --dataset_dir dataset --model_path outputs/models/best_model_transfer.h5 --out_dir outputs
   ```

4. Run Streamlit app  
   ```bash
   streamlit run streamlit_app.py
   ```

---

## 📊 Outputs

- Models saved in `outputs/models/`  
- Accuracy / Loss plots in `outputs/plots/`  
- Classification report & confusion matrix in `outputs/reports/`

---

## 🎯 Deliverables

- Training & evaluation scripts  
- Trained model (.h5)  
- Streamlit deployment app  
- Full repo ready for GitHub  

---

⚠️ **Note**: This is an academic project, not intended for clinical use.
