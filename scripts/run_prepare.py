from phase3_prep.config import PrepConfig
from phase3_prep.pipeline import run_data_preparation

cfg = PrepConfig.from_yaml("configs/portalegre.yaml")
summary = run_data_preparation(cfg)
print(summary)
