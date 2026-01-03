import os
import warnings
import logging
from PIL import Image
from colorama import init,Fore,Style
from transformers import VisionEncoderDecoderModel,ViTImageProcessor, AutoTokenizer

warnings.filterwarnings('ignore')
logging.getLogger('transformers').setLevel(logging.ERROR)
init(autoreset=True)

caption_model = None
caption_processor = None
caption_tokenizer = None

def load_caption_model():
    global caption_model, caption_processor, caption_tokenizer

    print(f"{Fore.CYAN}Loading model (first time only).....")
    model_name = "nlpconnect/vit-gpt2-image-captioning"

    caption_model = VisionEncoderDecoderModel.form_pretrained(model_name)
    caption_processor = ViTImageProcessor.from_pretrained(model_name)
    caption_tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"{Fore.GREEN}Model Loaded!\n")

def get_caption(image):
    global caption_model, caption_processor, caption_tokenizer
    if caption_model is None:
        load_caption_model()

    print(f"{Fore.YELLOW}Generating caption...")
    pixel_value = caption_processor(images=image, return_tensors="pt").pixel_values

    output_ids = caption_model.generate(pixel_value, max_length=16, num_beams=4)
    caption = caption_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return caption.strip()

def expand_text(caption, word_count):
    """Expand caption into longer description"""
    words = caption.split()

    if word_count == 30:
        # Create 30-word description
        text = f"This image depicts {caption}. The scene captures various elements and details "
        text += f"that create a comprehensive visual narrative. The composition includes "
        text += f"{' '.join(words[:3])} and other notable features."
    else:
        # Create 50-word summary
        text = f"The image presents {caption}, showcasing a detailed visual composition. "
        text += f"Upon examination, one can observe {' '.join(words[:2])} along with "
        text += f"surrounding elements that provide context. The overall presentation creates "
        text += f"a cohesive scene that effectively communicates the subject matter."

    # Truncate to exact word count
    return ' '.join(text.split()[:word_count])


def print_menu():
    """Display the menu options"""
    print(f"\n{Style.BRIGHT}{Fore.GREEN}{'='*55}")
    print("Image-to-Text Conversion")
    print(f"{'='*55}{Style.RESET_ALL}")
    print("1. Caption (5 words)")
    print("2. Description (30 words)")
    print("3. Summary (50 words)")
    print("4. Exit")
    print(f"{Fore.GREEN}{'='*55}{Style.RESET_ALL}\n")

def main():
    image_path = input(f"{Fore.BLUE}Enter image path (e.g test.jpg)")

    if not os.path.exists(image_path):
        print(f"{Fore.RED}Error: File '{image_path}' not Found!")
        return
    

    try:
        image = Image.open(image_path)
    except Exception as e:
        print(f"{Fore.RED}Error opening image: {e}")

        basic_caption = get_caption(image)
    print(f"{Fore.YELLOW}Basic caption: {Style.BRIGHT}{basic_caption}{Style.RESET_ALL}\n")

    # Menu loop
    while True:
        print_menu()
        choice = input(f"{Fore.CYAN}Enter choice (1-4): {Style.RESET_ALL}")

        if choice == "1":
            # 5-word caption
            words = basic_caption.split()[:5]
            result = ' '.join(words)
            print(f"\n{Fore.GREEN}Caption: {Style.BRIGHT}{result}{Style.RESET_ALL}\n")

        elif choice == "2":
            # 30-word description
            result = expand_text(basic_caption, 30)
            print(f"\n{Fore.GREEN}Description: {Style.BRIGHT}{result}{Style.RESET_ALL}\n")

        elif choice == "3":
            # 50-word summary
            result = expand_text(basic_caption, 50)
            print(f"\n{Fore.GREEN}Summary: {Style.BRIGHT}{result}{Style.RESET_ALL}\n")

        elif choice == "4":
            print(f"{Fore.GREEN}Goodbye!")
            break

        else:
            print(f"{Fore.RED}Invalid choice! Please enter 1-4.\n")


if __name__ == "__main__":
    main()
