/* TensorFlow's training JPEG path uses integer-fast IDCT and fancy upsampling.
 * Keep the decoder local to this experiment. See verify_offline_adapter.py for
 * the byte-for-byte comparison to the independently published PNG conversion. */
#include <stddef.h>
#include <stdio.h>
#include <setjmp.h>
#include <jpeglib.h>

struct decoder_error {
    struct jpeg_error_mgr base;
    jmp_buf abort;
};

static void fail(j_common_ptr common) {
    struct decoder_error *err = (struct decoder_error *)common->err;
    longjmp(err->abort, 1);
}

int atomic_decode_rgb(const unsigned char *input, unsigned long length,
                      unsigned char *rgb) {
    struct jpeg_decompress_struct d = {0};
    struct decoder_error err;
    d.err = jpeg_std_error(&err.base);
    err.base.error_exit = fail;
    if (setjmp(err.abort)) {
        jpeg_destroy_decompress(&d);
        return -1;
    }
    jpeg_create_decompress(&d);
    jpeg_mem_src(&d, input, length);
    if (jpeg_read_header(&d, TRUE) != JPEG_HEADER_OK ||
        d.image_width != 256 || d.image_height != 256 || d.num_components != 3) {
        jpeg_destroy_decompress(&d);
        return -2;
    }
    d.dct_method = JDCT_IFAST;
    d.do_fancy_upsampling = TRUE;
    d.out_color_space = JCS_RGB;
    jpeg_start_decompress(&d);
    while (d.output_scanline < d.output_height) {
        JSAMPROW row = rgb + 256 * 3 * d.output_scanline;
        jpeg_read_scanlines(&d, &row, 1);
    }
    jpeg_finish_decompress(&d);
    int status = d.err->num_warnings == 0 ? 0 : -3;
    jpeg_destroy_decompress(&d);
    return status;
}
