// Paste a copied image or an image link anywhere on the page with Ctrl+V
() => {
    document.addEventListener('paste', (event) => {
        const field = document.querySelector('#link textarea, #link input');
        const image = [...event.clipboardData.files].find((file) => file.type.startsWith('image/'));
        const text = event.clipboardData.getData('text').trim();

        // A copied image is uploaded like a normal file
        if (image) {
            const upload = document.querySelector('#scan input[type=file]');
            const files = new DataTransfer();
            files.items.add(image);
            upload.files = files.files;
            upload.dispatchEvent(new Event('change', { bubbles: true }));
            event.preventDefault();
            return;
        }

        // A copied link is put in the link field and loaded
        if (/^(https?:\/\/|data:image)/.test(text)) {
            field.value = text;
            field.dispatchEvent(new Event('input', { bubbles: true }));
            setTimeout(() => document.querySelector('#link button').click(), 100);
            event.preventDefault();
        }
    });
}
