import wandb

try:
    # 替换为你刚才在 Settings 确认的 Username
    run = wandb.init(entity="innovision", project="test_connection")
    wandb.log({"status": "it_works"})
    print("--- 成功！你的账号和权限没问题 ---")
    run.finish()
except Exception as e:
    print(f"--- 依然失败 ---")
    print(f"错误详情: {e}")