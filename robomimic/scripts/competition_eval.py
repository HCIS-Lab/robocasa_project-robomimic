import argparse
import json
import numpy as np
import time
import os
import shutil
import psutil
import sys
import socket
import traceback

from collections import OrderedDict

import torch
from torch.utils.data import DataLoader

import robomimic
import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.lang_utils as LangUtils
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.utils.log_utils import DataLogger, flush_warnings

class PrintLogger(object):
    """
    This class is copy from robomimic.utils.log_utils.PrintLogger
    This class redirects print statements to both console and a file.
    """
    def __init__(self, log_file):
        self.terminal = sys.stdout
        print('STDOUT will be forked to %s' % log_file)
        self.log_file = open(log_file, "a")

    def write(self, message):
        self.terminal.write(message) # <==可以註解，會取消把output寫到terminal
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        # this flush method is needed for python 3 compatibility.
        # this handles the flush command by doing nothing.
        # you might want to specify some extra behavior here.
        pass

def get_exp_dir(config, auto_remove_exp_dir=False):
    import datetime
    """
    This function is copy from robomimic.utils.train_utils.get_exp_dir
    It's modified to auto choose not to overwrite the directory.
    """
    # timestamp for directory names
    t_now = time.time()
    time_str = datetime.datetime.fromtimestamp(t_now).strftime('%Y%m%d%H%M%S')

    # create directory for where to dump model parameters, tensorboard logs, and videos
    base_output_dir = os.path.expanduser(config.train.output_dir)
    if not os.path.isabs(base_output_dir):
        # relative paths are specified relative to robomimic module location
        base_output_dir = os.path.join(robomimic.__path__[0], base_output_dir)
    base_output_dir = os.path.join(base_output_dir, config.experiment.name)
    if os.path.exists(base_output_dir):
        if auto_remove_exp_dir:
            print("REMOVING")
            shutil.rmtree(base_output_dir)

    # only make model directory if model saving is enabled
    output_dir = None
    if config.experiment.save.enabled:
        output_dir = os.path.join(base_output_dir, time_str, "models")
        os.makedirs(output_dir)

    # tensorboard directory
    log_dir = os.path.join(base_output_dir, time_str, "logs")
    os.makedirs(log_dir)

    # video directory
    video_dir = os.path.join(base_output_dir, time_str, "videos")
    os.makedirs(video_dir)

    # vis directory
    vis_dir = os.path.join(base_output_dir, time_str, "vis")
    os.makedirs(vis_dir)
    
    return log_dir, output_dir, video_dir, vis_dir

def train(config, device):
    """
    Train a model using the algorithm.
    """

    # first set seeds
    np.random.seed(42)
    torch.manual_seed(42)

    # set num workers
    torch.set_num_threads(8) # 使用CPU threads數(建議8-16)

    log_dir, ckpt_dir, video_dir, vis_dir = get_exp_dir(config)

    if config.experiment.logging.terminal_output_to_txt:
        # log stdout and stderr to a text file
        logger = PrintLogger(os.path.join(log_dir, 'log.txt'))
        sys.stdout = logger
        sys.stderr = logger

    # read config to set up metadata for observation modalities (e.g. detecting rgb observations)
    ObsUtils.initialize_obs_utils_with_config(config)

    # extract the metadata and shape metadata across all datasets
    env_meta_list = []
    shape_meta_list = []
    for dataset_cfg in config.train.data:
        dataset_path = os.path.expanduser(dataset_cfg["path"])
        ds_format = config.train.data_format
        if not os.path.exists(dataset_path):
            raise Exception("Dataset at provided path {} not found!".format(dataset_path))

        # load basic metadata from training file
        # print("\n============= Loaded Environment Metadata =============")
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path, ds_format=ds_format)

        # populate language instruction for env in env_meta
        env_meta["env_lang"] = dataset_cfg.get("lang", None)

        # update env meta if applicable
        from robomimic.utils.script_utils import deep_update
        deep_update(env_meta, dataset_cfg.get("env_meta_update_dict", {}))
        deep_update(env_meta, config.experiment.env_meta_update_dict)
        env_meta_list.append(env_meta)

        shape_meta = FileUtils.get_shape_metadata_from_dataset(
            dataset_path=dataset_path,
            action_keys=config.train.action_keys,
            all_obs_keys=config.all_obs_keys,
            ds_format=ds_format,
            verbose=False
        )
        shape_meta_list.append(shape_meta)

    if config.experiment.env is not None:
        env_meta["env_name"] = config.experiment.env
        print("=" * 30 + "\n" + "Replacing Env to {}\n".format(env_meta["env_name"]) + "=" * 30)

    eval_env_meta_list = []
    eval_shape_meta_list = []
    eval_env_name_list = []
    eval_env_horizon_list = []
    for (dataset_i, dataset_cfg) in enumerate(config.train.data):
        do_eval = dataset_cfg.get("do_eval", True)
        if do_eval is not True:
            continue
        eval_env_meta_list.append(env_meta_list[dataset_i])
        eval_shape_meta_list.append(shape_meta_list[dataset_i])
        eval_env_name_list.append(env_meta_list[dataset_i]["env_name"])
        horizon = dataset_cfg.get("horizon", config.experiment.rollout.horizon)
        eval_env_horizon_list.append(horizon)
    
    # create environments
    def env_iterator():
        for (env_meta, shape_meta, env_name) in zip(eval_env_meta_list, eval_shape_meta_list, eval_env_name_list):
            def create_env_helper(env_i=0):
                env_kwargs = dict(
                    env_meta=env_meta,
                    env_name=env_name,
                    render=False,
                    render_offscreen=config.experiment.render_video,
                    use_image_obs=shape_meta["use_images"],
                    seed=42 * 1000 + env_i,
                )
                env = EnvUtils.create_env_from_metadata(**env_kwargs)
                # handle environment wrappers
                env = EnvUtils.wrap_env_from_config(env, config=config)  # apply environment warpper, if applicable

                return env

            try:
                if config.experiment.rollout.batched:
                    from tianshou.env import SubprocVectorEnv
                    env_fns = [lambda env_i=i: create_env_helper(env_i) for i in range(config.experiment.rollout.num_batch_envs)]
                    env = SubprocVectorEnv(env_fns)
                    # env_name = env.get_env_attr(key="name", id=0)[0]
                else:
                    env = create_env_helper()
                    # env_name = env.name
            except Exception as e:
                print("EXCEPTION! creating envs for eval led to error:")
                print(traceback.print_exc())
                env = None
            # print(env)
            yield env

    print("")

    # setup for a new training run
    data_logger = DataLogger(
        log_dir,
        config,
        log_tb=False,
    )
    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta_list[0]["all_shapes"],
        ac_dim=shape_meta_list[0]["ac_dim"],
        device=device,
    )
    
    # save the config as a json file
    with open(os.path.join(log_dir, '..', 'config.json'), 'w') as outfile:
        json.dump(config, outfile, indent=4)

    ckpt_path = config.experiment.ckpt_path
    if ckpt_path is not None and os.path.isfile(os.path.expanduser(ckpt_path)):
        print("LOADING MODEL WEIGHTS FROM " + ckpt_path)
        from robomimic.utils.file_utils import maybe_dict_from_checkpoint
        ckpt_dict = maybe_dict_from_checkpoint(ckpt_path=ckpt_path)
        model.deserialize(ckpt_dict["model"])

    # # load training data
    lang_encoder = LangUtils.LangEncoder(
        device=device,
    )

    # print all warnings before training begins
    # print("*" * 50)
    # print("Warnings generated by robomimic have been duplicated here (from above) for convenience. Please check them carefully.")
    # flush_warnings()
    global WARNINGS_BUFFER
    WARNINGS_BUFFER = []
    # print("*" * 50)
    # print("")

    # main training loop
    best_valid_loss = None
    best_return = {k: -np.inf for k in eval_env_name_list} if config.experiment.rollout.enabled else None
    best_success_rate = {k: -1. for k in eval_env_name_list} if config.experiment.rollout.enabled else None
    last_ckpt_time = time.time()
    
    for epoch in range(0, config.train.num_epochs + 1): # epoch numbers start at 1        
        # if checkpoint directory is specified, load in new ckpt if exists
        ckpt_path = config.experiment.ckpt_path
        if ckpt_path is not None and os.path.isdir(os.path.expanduser(ckpt_path)):
            ckpt_path = os.path.join(ckpt_path, "models", f"model_epoch_{epoch}.pth")
            if os.path.exists(ckpt_path):
                print("LOADING MODEL WEIGHTS FROM " + ckpt_path)
                from robomimic.utils.file_utils import maybe_dict_from_checkpoint
                ckpt_dict = maybe_dict_from_checkpoint(ckpt_path=ckpt_path)
                model.deserialize(ckpt_dict["model"])
        
        # should_save_ckpt = False
        epoch_ckpt_name = "model_epoch_{}".format(epoch)
        ckpt_reason = None

        # Evaluate the model by by running rollouts

        # do rollouts at fixed rate or if it's time to save a new ckpt
        video_paths = None
        rollout_check = (epoch % config.experiment.rollout.rate == 0) #or (should_save_ckpt and ckpt_reason == "time") # remove this section condition, not desired when rollouts are expensive and saving frequent checkpoints
        if config.experiment.rollout.enabled and (epoch > config.experiment.rollout.warmstart) and rollout_check:
            # wrap model as a RolloutPolicy to prepare for rollouts
            rollout_model = RolloutPolicy(
                model,
                lang_encoder=lang_encoder,
            )

            num_episodes = config.experiment.rollout.n
            all_rollout_logs, video_paths = TrainUtils.rollout_with_stats(
                policy=rollout_model,
                envs=env_iterator(),
                horizon=eval_env_horizon_list,
                use_goals=config.use_goals,
                num_episodes=num_episodes,
                render=False,
                video_dir=video_dir if config.experiment.render_video else None,
                epoch=epoch,
                video_skip=config.experiment.get("video_skip", 5),
                terminate_on_success=config.experiment.rollout.terminate_on_success,
                del_envs_after_rollouts=True,
                data_logger=data_logger,
            )

            #### move this code to rollout_with_stats function to log results one by one ####
            # # summarize results from rollouts to tensorboard and terminal
            # for env_name in all_rollout_logs:
            #     rollout_logs = all_rollout_logs[env_name]
            #     for k, v in rollout_logs.items():
            #         if k.startswith("Time_"):
            #             data_logger.record("Timing_Stats/Rollout_{}_{}".format(env_name, k[5:]), v, epoch)
            #         else:
            #             data_logger.record("Rollout/{}/{}".format(k, env_name), v, epoch, log_stats=True)

            #     print("\nEpoch {} Rollouts took {}s (avg) with results:".format(epoch, rollout_logs["time"]))
            #     print('Env: {}'.format(env_name))
            #     print(json.dumps(rollout_logs, sort_keys=True, indent=4))

            # checkpoint and video saving logic
            updated_stats = TrainUtils.should_save_from_rollout_logs(
                all_rollout_logs=all_rollout_logs,
                best_return=best_return,
                best_success_rate=best_success_rate,
                epoch_ckpt_name=epoch_ckpt_name,
                save_on_best_rollout_return=config.experiment.save.on_best_rollout_return,
                save_on_best_rollout_success_rate=config.experiment.save.on_best_rollout_success_rate,
            )
            best_return = updated_stats["best_return"]
            best_success_rate = updated_stats["best_success_rate"]
            epoch_ckpt_name = updated_stats["epoch_ckpt_name"]
            if updated_stats["ckpt_reason"] is not None:
                ckpt_reason = updated_stats["ckpt_reason"]
        
        # # Only keep saved videos if the ckpt should be saved (but not because of validation score)
        # should_save_video = (should_save_ckpt and (ckpt_reason != "valid")) or config.experiment.keep_all_videos
        # if video_paths is not None and not should_save_video:
        #     for env_name in video_paths:
        #         os.remove(video_paths[env_name])

        # Finally, log memory usage in MB
        # process = psutil.Process(os.getpid())
        # mem_usage = int(process.memory_info().rss / 1000000)
        # data_logger.record("System/RAM Usage (MB)", mem_usage, epoch)
        # print("\nEpoch {} Memory Usage: {} MB\n".format(epoch, mem_usage))

    # terminate logging
    data_logger.close()
    return best_success_rate    

def eval_once(config_path, horizon):
    error = False
    if config_path is not None:
        ext_cfg = json.load(open(config_path, 'r'))
        config = config_factory(ext_cfg["algo_name"])
        # update config with external json - this will throw errors if
        # the external config has keys not present in the base algo config
        with config.values_unlocked():
            config.update(ext_cfg)
            
            config.train.data = config.train.data[:1]
            config.train.data[0]["do_eval"] = True # 確保跑eval
            # if len(config.train.data) != 1:
            #     error = True
            #     print(f"Expected exactly 1 dataset in config.train.data, but got {len(config.train.data)}")
            #     return 0.0, 0.0, error
            config.experiment.rollout.n = 10 # 修改只跑10次
            config.train.data[0]["horizon"] = horizon # 修改horizon(最大步數)

    # get torch device
    device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)

    # lock config to prevent further modifications and ensure missing keys raise errors
    config.lock()

    start_time = time.time()
    try:
        # run full training script (which includes rollout)
        best_success_rate = train(config, device=device)
        success = sum(best_success_rate.values()) / len(best_success_rate) if len(best_success_rate) else 0
        print("Best Success Rate: ", success)

    except Exception as e:
        error = True
        print("Run failed:", e)
        success = 0.0

    total_time = time.time() - start_time

    print(f"[Eval Summary] Success Rate = {success:.2f}, Time = {total_time:.2f}s")
    return success, total_time, error


def main(checkpoint_dir, config_paths, horizons):
    names = []
    success_rates = []
    execution_times = []
    errors = []
    for config_path in config_paths:
        try:
            phase_num = os.path.basename(os.path.dirname(config_path))  # 取出 phase1
            object_name = os.path.splitext(os.path.basename(config_path))[0]  # 取出 cupcake
            horizon = horizons[f"{object_name}_{phase_num}"]
        except Exception:
            raise KeyError(f"Horizons not found for config: {os.path.splitext(os.path.basename(config_path))[0]}. Add it in the horizons dictionary.")
        print(f"Evaluating config: {config_path} with horizon: {horizon}")

        names.append(f"{object_name}_{phase_num}")
        if os.path.getsize(config_path) == 0:
            # json檔案是空的
            success_rates.append(0)
            execution_times.append(0)
            errors.append(False)
        else:
            success, total_time, error = eval_once(config_path, horizon)
            success_rates.append(success)
            execution_times.append(total_time)
            errors.append(error)
    print("\nEvaluation Summary:")
    print(f"Names: {names}")
    print(f"Success Rates: {success_rates}")
    print(f"Execution Times: {execution_times}")
    print(f"Errors: {errors}")

    # Save success and time to JSON for eval_config.py
    result_path = os.path.join(checkpoint_dir, "eval_summary.json")
    result = {
        "names": names,
        "success_rates": success_rates,
        "execution_times": execution_times,
        "errors": errors
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to: {result_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="/workspace/checkpoint_submission", help="Directory containing config files")
    parser.add_argument("--hdf5_map", type=str, default=None, help="Path to JSON file mapping environment keys to hdf5 paths (optional)")
    args = parser.parse_args()

    checkpoint_dir = args.dir
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"\n[ERROR] Directory {checkpoint_dir} does not exist.")

    hdf5_override_path = args.hdf5_map
    hdf5_override = None
    if hdf5_override_path:
        try:
            with open(hdf5_override_path, 'r') as f:
                hdf5_override = json.load(f)
        except Exception as e:
            raise RuntimeError(f"\n[ERROR] Failed to load hdf5 map from {hdf5_override_path}: {e}")

    # Horizon 規則表：可客製每個 phase + object 的 horizon
    horizons = {
        "cupcake_phase1": 700,
        "cupcake_phase2": 700,
        "can_phase1": 700,
        "can_phase2": 700,
        "bell_pepper_phase1": 700,
        "bell_pepper_phase2": 700,
        "mug_phase1": 700,
        "mug_phase2": 700,
        "egg_phase1": 700,
        "egg_phase2": 700,
        "cheese_phase1": 700,
        "cheese_phase2": 700,
        # 如果有其他物品或階段，請在此添加
    }

    # 取得所有 json config 路徑
    config_paths = []
    path = os.path.join(checkpoint_dir, "config/phase1", "*.json")
    for phase in ['phase1', 'phase2']:
        for object_ in ['cupcake', 'can', 'bell_pepper', 'mug', 'egg']:#, 'cheese'
            object_path = os.path.join(checkpoint_dir, "config", phase, object_+".json")
            if not os.path.exists(object_path):
                raise RuntimeError(f"\n[ERROR] Path {object_path} does not exist")
            config_paths.append(object_path)
    
    main(checkpoint_dir, config_paths, horizons)

    # from datetime import datetime
    # log_lines = []
    # summary_json = {
    #     "success_rates": [],
    #     "execution_times": [],
    #     "errors": []
    # }

    # for cfg_path in config_paths:
    #     try:
    #         with open(cfg_path, "r") as f:
    #             cfg = json.load(f)

    #         if cfg == {}:
    #             print(f"[SKIP] Empty JSON detected at {cfg_path}, skipping...")
    #             log_lines.append(f"{cfg_path}: SKIPPED (Empty config)")
    #             continue

    #         for i, ds in enumerate(cfg.get("train", {}).get("data", [])):
    #             env_name = cfg.get("experiment", {}).get("env", None)
    #             phase = f"phase{1 + i}"
    #             key = f"{env_name}_{phase}"

    #             if key in hdf5_override:
    #                 print(f"[INFO] Overriding hdf5 path for key: {key}")
    #                 cfg["train"]["data"][i]["path"] = hdf5_override[key]

    #             custom_horizon = custom_horizon_map.get(key, 1000)
    #             cfg["train"]["data"][i]["horizon"] = custom_horizon

    #         tmp_cfg_path = os.path.join("/tmp", f"{os.path.basename(cfg_path)}")
    #         with open(tmp_cfg_path, "w") as out:
    #             json.dump(cfg, out, indent=4)

    #         print(f"[EVAL] Running {tmp_cfg_path} with custom horizon settings")
    #         try:
    #             success, total_time = eval_once(tmp_cfg_path, custom_horizon)
    #             summary_json["success_rates"].append(success)
    #             summary_json["execution_times"].append(total_time)
    #             summary_json["errors"].append(None)
    #             log_lines.append(f"{cfg_path}: SUCCESS rate={success:.2f}, time={total_time:.2f}s")

    #         except Exception as e_inner:
    #             print(f"[ERROR] eval_once failed for {cfg_path}: {e_inner}")
    #             summary_json["success_rates"].append(0.0)
    #             summary_json["execution_times"].append(0.0)
    #             summary_json["errors"].append(str(e_inner))
    #             log_lines.append(f"{cfg_path}: ERROR during eval_once - {e_inner}")

    #     except Exception as e_outer:
    #         print(f"[ERROR] Failed to process {cfg_path}: {e_outer}")
    #         log_lines.append(f"{cfg_path}: ERROR loading JSON - {e_outer}")

    # # 儲存總結 —— 存在使用者指定的 dir 中
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # result_dir = os.path.join(checkpoint_dir, "eval_summary_" + timestamp)
    # os.makedirs(result_dir, exist_ok=True)

    # with open(os.path.join(result_dir, "log.txt"), "w") as log_f:
    #     for line in log_lines:
    #         log_f.write(line + "\n")

    # with open(os.path.join(result_dir, "eval_summary.json"), "w") as json_f:
    #     json.dump(summary_json, json_f, indent=2)

    # print(f"[DONE] Summary written to: {result_dir}/log.txt and eval_summary.json")
