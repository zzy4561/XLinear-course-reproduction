# Recipe transcribed from the author's archived MLPAer_DE_168_24.log.
model_name=XLinear
root_path_name=./dataset/EPF/
data_path_name=DE.csv
data_name=custom
random_seed=2025

python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --data $data_name \
    --model $model_name \
    --model_id DE_168_24 \
    --features MS \
    --target OT \
    --seq_len 168 \
    --label_len 48 \
    --pred_len 24 \
    --enc_in 3 \
    --d_model 512 \
    --t_ff 256 \
    --c_ff 3 \
    --usenorm 1 \
    --t_dropout 0.1 \
    --c_dropout 0.1 \
    --embed_dropout 0.1 \
    --head_dropout 0.7 \
    --batch_size 16 \
    --train_epochs 30 \
    --patience 6 \
    --des Exp \
    --itr 1 \
    --learning_rate 0.0001
