class VoiceAssistantController {
  private lastSpokenText = '';
  private lastSpokenAt = 0;

  isSupported(): boolean {
    return typeof window !== 'undefined' && 'speechSynthesis' in window;
  }

  stop(): void {
    if (!this.isSupported()) return;
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore speech synthesis cancellation errors
    }
  }

  speak(
    text: string,
    options: {
      enabled: boolean;
      cooldownMs: number;
      priority?: 'normal' | 'high';
    }
  ): boolean {
    if (!options.enabled || !this.isSupported() || !text.trim()) {
      return false;
    }

    const now = Date.now();
    const isHigh = options.priority === 'high';

    // Avoid repeating the exact same instruction back-to-back within 2.5x cooldown
    if (
      text === this.lastSpokenText &&
      now - this.lastSpokenAt < options.cooldownMs * 2.5 &&
      !isHigh
    ) {
      return false;
    }

    if (!isHigh && now - this.lastSpokenAt < options.cooldownMs) {
      return false;
    }

    if (!isHigh && window.speechSynthesis.speaking) {
      return false;
    }

    try {
      if (isHigh) {
        window.speechSynthesis.cancel();
      }
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 0.98;
      utterance.pitch = 1.0;
      utterance.volume = 0.95;
      utterance.lang = 'en-US';
      window.speechSynthesis.speak(utterance);
      this.lastSpokenText = text;
      this.lastSpokenAt = now;
      return true;
    } catch {
      return false;
    }
  }
}

export const voiceAssistant = new VoiceAssistantController();
