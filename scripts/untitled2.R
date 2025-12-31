library(config)
getwd()
file.exists("config.yml")
config::get()


cfg <- config::get(file = "config.yml")
str(cfg, max.level = 2)


cfg <- config::get(file = "config/config.yml")
