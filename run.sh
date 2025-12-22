conda activate pneumothorax
TRAIN_DIR="../../../../scratch/agupt344/siim-acr-pneumothorax"  # Update this path to your dataset location
SAVE_DIR="run/"
N_EPOCHS=350
BATCH_SIZE=8
LOSS="mixed"

python code/run.py swin-unet \
  --train-dir $TRAIN_DIR \
  --loss $LOSS \
  --n_epochs $N_EPOCHS \
  --batch_size $BATCH_SIZE \
  --model-save-dir $SAVE_DIR