export PYTHONPATH="/mnt/vita/scratch/vita-students/users/myriam/prolip/src:$PYTHONPATH"
python -m prolip_train.main \
    --name MMlipTRAINING2 \
    --resume latest \
    --prolip-logs /mnt/vita/scratch/vita-students/users/myriam/prolip/logs\
    --train-num-samples 8000000 \
    --save-frequency 1 \
    --save-most-recent \
    --zeroshot-frequency 1 \
    --train-data '/mnt/vita/scratch/datasets/vlm/laion_400m/laion400m-data/{00000..41407}.tar' \
    --val-data '/mnt/vita/scratch/datasets/vlm/laion_400m/laion400m-data/{00000..00010}.tar'\
    --val-num-samples 10000
    --dataset-type webdataset \
    --lr 3e-5 --warmup 200      \
    --beta1 0.9 \
    --beta2 0.95 \
    --warmup 200 \
    --wd 0.01 \
    --batch-size 256 \
    --aug-cfg scale='(0.8, 1.0)' color_jitter='(0.32, 0.32, 0.32, 0.08)' color_jitter_prob=0.8 gray_scale_prob=0.2 \
    --epochs=10 \
    --workers=64 \
    --model ViT-B-16-ProLIP-long \
    --precision 'amp_bf16' \
    --gather-with-grad \
    --force-image-size 224 \
    --grad-checkpointing \
    --log-every-n-steps 32 \
    --seed 0 \
    --wandb-project-name "prolipfigs "\
    --mmlip \
    --num-heads-text 0 &
wait


# More models can be found here: https://github.com/mlfoundations/open_clip/blob/main/docs/datacomp_models.md
# Model Config: hf-hub:laion/CLIP-ViT-B-16-DataComp.L-s1B-b8K
# {'model_cfg': {'embed_dim': 512,
#                'vision_cfg': {'image_size': 224, 'layers': 12, 'width': 768, 'patch_size': 16},
#                'text_cfg': {'context_length': 77, 'vocab_size': 49408, 'width': 512, 'heads': 8, 'layers': 12}},
#  'preprocess_cfg': {'mean': [0.48145466, 0.4578275, 0.40821073], 'std': [0.26862954, 0.26130258, 0.27577711]}}