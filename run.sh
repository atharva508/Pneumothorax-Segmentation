conda activate cil
cd ~/semantic_segmentation/unet-swin/
SAVE_DIR="run/"
N_EPOCHS=350
BATCH_SIZE=8
LOSS="mixed"

python code/run.py swin-unet \
  --train-dir "../../../../scratch/agupt344/siim-acr-pneumothorax" \
  --loss $LOSS \
  --n_epochs $N_EPOCHS \
  --batch_size $BATCH_SIZE \
  --model-save-dir $SAVE_DIR