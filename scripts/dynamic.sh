mkdir -p ./out/logs

backbone='Decoder'
loss='MMPD'
data='dynamic'
patch_size=12

for out_len in 60 120 180 300; do
    log_time=$(date +"%y-%m-%d-%H-%M-%S")

    python -u main_mmpd.py  --data $data --backbone $backbone --loss_func $loss --in_len 600 --out_len $out_len \
        --training True \
        --patch_size $patch_size --d_layers 2 --d_model 256 --d_ff 512 --n_heads 4 \
        --weighted True --point_weight 0.01 \
        --d_diffusion 256 --diffusion_layers 1 --radius 3 --max_diffusion_steps 1000 --beta_schedule linear \
        --batch_size 256 --learning_rate 1e-4 --lradj cosine --train_epochs 20 --patience 5 --gpu 0 \
        --testing False \
        > ./out/logs/Time${log_time}_Train_data${data}_il600_ol${out_len}_backbone${backbone}_loss${loss}.log 2>&1
done

for out_len in 60 120 180 300; do
    log_time=$(date +"%y-%m-%d-%H-%M-%S")

    python -u main_mmpd.py  --data $data --backbone $backbone --loss_func $loss --in_len 600 --out_len $out_len \
        --training False \
        --patch_size $patch_size --d_layers 2 --d_model 256 --d_ff 512 --n_heads 4 \
        --weighted True --point_weight 0.01 \
        --d_diffusion 256 --diffusion_layers 1 --radius 3 --max_diffusion_steps 1000 --beta_schedule linear \
        --testing True --prob_pred True --test_batch_num -1 \
        --batch_size 32 --gpu 0 \
        --sample_num 100 --num_sampling_steps 20 --temperature 1.0 --gmm_components 10 --prior_pi_decay 0.5 --prior_precision_shape 1e2 --gmm_iterations 10 \
        > ./out/logs/Time${log_time}_Test_data${data}_il600_ol${out_len}_backbone${backbone}_loss${loss}.log 2>&1
done