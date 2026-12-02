"""M2 LoRA SFT entry point. See gdtaid.training for local data requirements."""
from gdtaid.training import train_sft, training_parser


if __name__ == "__main__":
    train_sft(training_parser("sft").parse_args())
