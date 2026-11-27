filters = {
    "wandb" : {"project" : lambda x: x == 'SeedComparison'},
    # Both S3D seed studies; results.ipynb tells them apart by admin.config_path
    "admin" : {"config_path" : lambda x: x.endswith(('S3D_13idpda6.toml', 'S3D_czopef0v.toml'))},
}

drop_keys = [] #no drop keys means runs can be imported with typing

# drop_keys = [
#     ["results", "test_shuff"],
#     ["results", "check_name"],
# ]
