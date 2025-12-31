
cs <- df %>% count(cluster, sort = TRUE)
print(cs)
test<-df %>%
  filter(cluster != 0) %>%
  arrange(cluster, desc(cluster_prob)) %>%
  group_by(cluster) %>%
  slice_head(n = 5) %>%
  ungroup() %>%
  select(cluster, cluster_prob, hospital, heading, desc)

Sys.getenv("RETICULATE_PYTHON")
Sys.getenv("RETICULATE_AUTOCONFIGURE")
library(config)
config::get()
