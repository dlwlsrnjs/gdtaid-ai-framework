"""M4 four-class mDeBERTa (or compatible encoder) training entry point."""
from gdtaid.training import train_risk_classifier, training_parser


if __name__ == "__main__":
    train_risk_classifier(training_parser("classifier").parse_args())
