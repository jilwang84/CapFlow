
import argparse
from model.configs import TrainConfig
from model.trainer_mblora import train_mblora
from data.download_data import download


def main():
    parser = argparse.ArgumentParser()
    TrainConfig.add_argparse_args(parser)
    args = parser.parse_args()
    cfg = TrainConfig.from_parsed_args(args)

    # Pass cfg into the trainer
    download(["datasets"])
    train_mblora(cfg)


if __name__ == "__main__":
    main()

