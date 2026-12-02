"""M4 experimental confidence/risk weighted DPO entry point."""
from gdtaid.training import train_dpo, training_parser


if __name__ == "__main__":
    train_dpo(training_parser("dpo").parse_args())
