@echo off
REM EDA-GCL baseline experiment batch script

cd /d D:\binZhao\IG-ACS\baseline\EDA-GCL-main

REM Create log directory
if not exist zhebi mkdir zhebi
if not exist zhebi\logs mkdir zhebi\logs

echo ==========================================
echo EDA-GCL Baseline Experiments Start
echo ==========================================

REM ACM - random
echo [1/12] Running ACM - random
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/ACM_masked/random > zhebi\logs\ACM_random_train.log 2>&1
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/ACM_masked/random > zhebi\logs\ACM_random_search.log 2>&1
echo [1/12] ACM - random done

REM ACM - degree
echo [2/12] Running ACM - degree
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/ACM_masked/degree > zhebi\logs\ACM_degree_train.log 2>&1
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/ACM_masked/degree > zhebi\logs\ACM_degree_search.log 2>&1
echo [2/12] ACM - degree done

REM ACM - dice
echo [3/12] Running ACM - dice
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/ACM_masked/dice > zhebi\logs\ACM_dice_train.log 2>&1
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/ACM_masked/dice > zhebi\logs\ACM_dice_search.log 2>&1
echo [3/12] ACM - dice done

REM ACM - marginal
echo [4/12] Running ACM - marginal
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/ACM_masked/marginal > zhebi\logs\ACM_marginal_train.log 2>&1
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/ACM_masked/marginal > zhebi\logs\ACM_marginal_search.log 2>&1
echo [4/12] ACM - marginal done

REM DBLP - random
echo [5/12] Running DBLP - random
python train_homo.py --dataset DBLP --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/DBLP_masked/random > zhebi\logs\DBLP_random_train.log 2>&1
python community_search.py --dataset DBLP --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/DBLP_masked/random > zhebi\logs\DBLP_random_search.log 2>&1
echo [5/12] DBLP - random done

REM DBLP - degree
echo [6/12] Running DBLP - degree
python train_homo.py --dataset DBLP --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/DBLP_masked/degree > zhebi\logs\DBLP_degree_train.log 2>&1
python community_search.py --dataset DBLP --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/DBLP_masked/degree > zhebi\logs\DBLP_degree_search.log 2>&1
echo [6/12] DBLP - degree done

REM DBLP - dice
echo [7/12] Running DBLP - dice
python train_homo.py --dataset DBLP --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/DBLP_masked/dice > zhebi\logs\DBLP_dice_train.log 2>&1
python community_search.py --dataset DBLP --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/DBLP_masked/dice > zhebi\logs\DBLP_dice_search.log 2>&1
echo [7/12] DBLP - dice done

REM DBLP - marginal
echo [8/12] Running DBLP - marginal
python train_homo.py --dataset DBLP --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/DBLP_masked/marginal > zhebi\logs\DBLP_marginal_train.log 2>&1
python community_search.py --dataset DBLP --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/DBLP_masked/marginal > zhebi\logs\DBLP_marginal_search.log 2>&1
echo [8/12] DBLP - marginal done

REM IMDB - random
echo [9/12] Running IMDB - random
python train_homo.py --dataset IMDB --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/IMDB_masked/random > zhebi\logs\IMDB_random_train.log 2>&1
python community_search.py --dataset IMDB --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/IMDB_masked/random > zhebi\logs\IMDB_random_search.log 2>&1
echo [9/12] IMDB - random done

REM IMDB - degree
echo [10/12] Running IMDB - degree
python train_homo.py --dataset IMDB --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/IMDB_masked/degree > zhebi\logs\IMDB_degree_train.log 2>&1
python community_search.py --dataset IMDB --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/IMDB_masked/degree > zhebi\logs\IMDB_degree_search.log 2>&1
echo [10/12] IMDB - degree done

REM IMDB - dice
echo [11/12] Running IMDB - dice
python train_homo.py --dataset IMDB --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/IMDB_masked/dice > zhebi\logs\IMDB_dice_train.log 2>&1
python community_search.py --dataset IMDB --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/IMDB_masked/dice > zhebi\logs\IMDB_dice_search.log 2>&1
echo [11/12] IMDB - dice done

REM IMDB - marginal
echo [12/12] Running IMDB - marginal
python train_homo.py --dataset IMDB --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/IMDB_masked/marginal > zhebi\logs\IMDB_marginal_train.log 2>&1
python community_search.py --dataset IMDB --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/IMDB_masked/marginal > zhebi\logs\IMDB_marginal_search.log 2>&1
echo [12/12] IMDB - marginal done

echo ==========================================
echo All experiments completed!
echo Logs saved in: zhebi\logs\
echo ==========================================
pause
