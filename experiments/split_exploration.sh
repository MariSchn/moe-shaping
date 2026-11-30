# Split routing on the split_background target, with no bonus, discounted UCB (discount
# 0.5) or aux-free load balancing (best schedule from lb_gamma_decay.sh) on the selector.
# Seeds 0-7 of a method run in parallel, the methods one after another.
UCB="router.selector._target_=model.router.UCBRouter +router.selector.ucb_weight=1.0 +router.selector.per_step=true +router.selector.discount=0.5"
LB="router.selector._target_=model.router.LoadBalancingRouter +router.selector.gamma=2e-3 +router.selector.decay_start=0 +router.selector.decay_end=1500"
for method in none ucb lb; do
    case $method in none) overrides="";; ucb) overrides=$UCB;; lb) overrides=$LB;; esac
    for seed in {0..7}; do
        python src/main.py router=split target=split_background $overrides seed=$seed wandb.run_name="'Split Routing - Selector bonus $method'" hydra.run.dir="./outputs/split-exploration/$method-seed$seed" &
        sleep 5
    done
    wait
done
