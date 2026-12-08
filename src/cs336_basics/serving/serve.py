import argparse
import torch

from cs336_basics.serving.decode import Decode

from typing import List

def parse_args(arg_list: List[str] | None = None):
    argparser = argparse.ArgumentParser()

    argparser.add_argument("--tokenizer_path", required=True, type=str)
    argparser.add_argument("--model_path", required=True, type=str, default=None)

    argparser.add_argument("--device", required=False, type=torch.device, default=None)


    flags = argparser.parse_args(arg_list)
    return flags

def main(arg_list: List[str] | None = None):
    flags = parse_args(arg_list)

    dec = Decode(
        tokenizer_path = flags.tokenizer_path,
        model_path = flags.model_path,
        device = flags.device
    )

    generation_types = {
        1 : dec.complete_greedy,
        2 : dec.complete_top_p,
        3 : dec.complete_full
    }

    curr_gen_type = 1
    max_tokens_generated = -1
    temp = 1
    p = 1


    while True:
        print()
        print("1. Prompt")
        print("2. Options")
        print("3. Exit")

        choice_1 = int(input("Choose one of the above options (enter the corresponding number): "))

        if choice_1 == 1:
            while True:
                print()
                prompt = input("Enter prompt (q to exit to main menu): ")

                if prompt.strip().lower() == 'q':
                    break

                if max_tokens_generated < 0:
                    max_tokens_generated = dec.model.context_length - len(dec.tokenizer.encode(prompt))

                gen_args = {
                    1 : [prompt, max_tokens_generated],
                    2 : [prompt, max_tokens_generated, temp, p],
                    3 : [prompt, max_tokens_generated, temp]
                }

                print()
                res = generation_types[curr_gen_type](*gen_args[curr_gen_type])
                print(f"Completed: {prompt}{res}")

        if choice_1 == 2:
            while True:
                print()
                print("1. Update Generation Type")
                print("2. Update Generation Parameters")
                print("3. Reset everything to default")
                print("4. Return to main menu")

                choice_2 = int(input("Which option would you like to do: "))

                if choice_2 == 4:
                    break

                if choice_2 == 1:
                    print()
                    print("1. Greedy Decoding")
                    print("2. Top-p Decoding")
                    print("3. Full Distribution Decoding")

                    choice_3 = int(input("Which generation type would you like: "))

                    if choice_3 == 1:
                        curr_gen_type = 1
                        print(f"Greedy decoding set with parameters: max_tokens_generated={max_tokens_generated}")

                    if choice_3 == 2:
                        curr_gen_type = 2
                        print(f"Top-p decoding set with parameters: max_tokens_generated={max_tokens_generated}, temp={temp}, p={p}")

                    if choice_3 == 3:
                        curr_gen_type = 3
                        print(f"Full distribution decoding set with parameters: max_tokens_generated={max_tokens_generated}, temp={temp}")
                if choice_2 == 2:
                    while True:
                        print()
                        print("1. Update max_tokens_generated")

                        if curr_gen_type == 2 or curr_gen_type == 3:
                            print("2. Update temperature")

                        if curr_gen_type == 2:
                            print("3. Update p")

                        choice_3 = input("Which parameter would you like to update (enter q to return back to options): ")

                        if choice_3.strip().lower() == "q":
                            break

                        choice_3 = int(choice_3)

                        if choice_3 == 1:
                            print()
                            max_tokens_generated = int(input("What would you like to set max_tokens_generated to (negative means generate unlimited tokens): "))

                        if choice_3 == 2 and (curr_gen_type == 2 or curr_gen_type == 3):
                            print()
                            temp = float(input("What would you like to set temperature to (must satisfy 0 < temp): "))

                        if choice_3 == 3 and curr_gen_type == 2:
                            print()
                            p = float(input("What would you like to set p to (must satisfy 0 < p <= 1): "))
                if choice_2 == 3:
                    curr_gen_type = 1
                    max_tokens_generated = -1
                    temp = 1
                    p = 1

                    print("Default parameters set")
        if choice_1 == 3:
            break

if __name__ == '__main__':
    main()
