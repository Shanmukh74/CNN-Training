import pygame
import torch
import numpy as np
import math
from model import SimpleCNN

# Initialize Pygame and Font Engine
pygame.init()
pygame.font.init()

# --- UI Layout Dimensions ---
CANVAS_SIZE = 300
UI_WIDTH = 380
HEIGHT = 350
screen = pygame.display.set_mode((CANVAS_SIZE + UI_WIDTH, HEIGHT))
pygame.display.set_caption("Neural Vision: Live CNN Engine")

# --- Modern Dark Mode Palette ---
BG_COLOR = (24, 24, 27)          # Deep Zinc
CANVAS_BG = (15, 15, 18)         # Pitch Black/Zinc
TEXT_DIM = (161, 161, 170)       # Muted Text
TEXT_BRIGHT = (244, 244, 245)    # White Text
BAR_BG = (63, 63, 70)            # Empty Progress Bar
ACCENT_COLOR = (16, 185, 129)    # Neon Emerald Green
BRUSH_COLOR = (255, 255, 255)

# --- Typography ---
# Using a clean system sans-serif font instead of bulky monospace
sys_font = 'segoeui, helvetica, arial'
title_font = pygame.font.SysFont(sys_font, 22, bold=True)
label_font = pygame.font.SysFont(sys_font, 16, bold=True)
big_font = pygame.font.SysFont(sys_font, 48, bold=True)

# --- Boot up the Model ---
model = SimpleCNN()
try:
    model.load_state_dict(torch.load('cnn_weights.pth', weights_only=True))
except FileNotFoundError:
    print("Error: Run train.py first to generate cnn_weights.pth!")
    pygame.quit()
    exit()
model.eval()

# --- Canvas Setup ---
canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
canvas.fill(CANVAS_BG)
drawing = False
last_pos = None
probs = np.zeros(10)

def predict_digit(surface):
    # Scale the canvas down to the 28x28 matrix the model expects
    small = pygame.transform.smoothscale(surface, (28, 28))
    array = pygame.surfarray.pixels3d(small)

    # Isolate one color channel and transpose axes
    gray = np.transpose(array[:, :, 0])

    # Normalize and format into a PyTorch Tensor
    tensor = torch.FloatTensor(gray) / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze().numpy()
    return probabilities

def draw_line_round_corners(surface, color, start, end, radius):
    """Helper to draw smooth continuous lines so fast mouse movements don't leave gaps"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = max(abs(dx), abs(dy))
    for i in range(distance):
        x = int(start[0] + float(i) / distance * dx)
        y = int(start[1] + float(i) / distance * dy)
        pygame.draw.circle(surface, color, (x, y), radius)

# --- Main Loop ---
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            drawing = True
            last_pos = pygame.mouse.get_pos()
        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False
            last_pos = None
            probs = predict_digit(canvas)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                canvas.fill(CANVAS_BG)
                probs = np.zeros(10)

    # Handle Drawing Stroke
    if drawing:
        current_pos = pygame.mouse.get_pos()
        # Only draw if inside the canvas area
        if current_pos[0] < CANVAS_SIZE:
            if last_pos and last_pos[0] < CANVAS_SIZE:
                draw_line_round_corners(canvas, BRUSH_COLOR, last_pos, current_pos, 14)
            else:
                pygame.draw.circle(canvas, BRUSH_COLOR, current_pos, 14)
            last_pos = current_pos

    # 1. Render Backgrounds
    screen.fill(BG_COLOR)
    screen.blit(canvas, (0, 0))

    # Draw a subtle separator line
    pygame.draw.line(screen, BAR_BG, (CANVAS_SIZE, 0), (CANVAS_SIZE, HEIGHT), 2)

    # 2. Render UI Headers
    ui_x = CANVAS_SIZE + 25
    screen.blit(title_font.render("Live Neural Activation", True, TEXT_BRIGHT), (ui_x, 15))

    # 3. Render Progress Bars & Logits
    pred = np.argmax(probs)
    has_drawing = np.max(probs) > 0

    bar_x = ui_x + 65
    bar_max_width = 220
    bar_height = 14

    for i, p in enumerate(probs):
        y_pos = 60 + (i * 22)

        # Highlight the winning digit
        is_winner = (i == pred and has_drawing)
        accent = ACCENT_COLOR if is_winner else TEXT_BRIGHT
        text_color = TEXT_BRIGHT if is_winner else TEXT_DIM

        # Digit Label (e.g., "0:")
        screen.blit(label_font.render(f"{i}", True, text_color), (ui_x, y_pos - 3))

        # Empty Background Bar
        pygame.draw.rect(screen, BAR_BG, (bar_x, y_pos, bar_max_width, bar_height), border_radius=4)

        # Filled Probability Bar
        fill_width = int(p * bar_max_width)
        if fill_width > 0:
            pygame.draw.rect(screen, accent, (bar_x, y_pos, fill_width, bar_height), border_radius=4)

        # Percentage Text
        pct_text = label_font.render(f"{p*100:04.1f}%", True, text_color)
        screen.blit(pct_text, (bar_x + bar_max_width + 10, y_pos - 3))

    # 4. Render Final Prediction Box
    guess_str = str(pred) if has_drawing else "?"
    guess_color = ACCENT_COLOR if has_drawing else TEXT_DIM

    guess_label = title_font.render("NETWORK GUESS: ", True, TEXT_DIM)
    screen.blit(guess_label, (ui_x, HEIGHT - 55))

    guess_value = big_font.render(guess_str, True, guess_color)
    screen.blit(guess_value, (ui_x + 200, HEIGHT - 75))

    # 5. Render Instructions
    screen.blit(label_font.render("[ Spacebar to Clear Canvas ]", True, BAR_BG), (20, HEIGHT - 30))

    pygame.display.flip()

pygame.quit()