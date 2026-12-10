; ============================================================================
; os/drivers.asm — Pure x86-64 Bare-Metal Hardware Drivers
;
;   1. COM1 Serial UART (0x3F8, 115200 8N1) — raw UTF-8 TX & RX
;   2. VGA Text Mode (0xB8000, 80x25, color attributes, HW cursor, scrolling,
;      clean UTF-8 decoder with Cyrillic transliteration on VGA)
;   3. PS/2 Keyboard Controller (0x60/0x64 polling, scancode set 1 -> ASCII)
;   4. PIT Channel 2 + RDTSC calibrated nanosecond timer & microsecond delay
;   5. QEMU / Bochs / ACPI clean poweroff
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define KEY_PAGEUP          0x107
%define KEY_PAGEDOWN        0x108
%define SCROLLBACK_LINES    256
%define SCROLLBACK_MASK     (SCROLLBACK_LINES - 1)

section .text

global serial_init
global serial_putc
global serial_try_getc
global vga_clear
global vga_set_color
global vga_putc_utf8
global console_write
global console_write_cstr
global console_putc
global console_md_begin
global console_md_end
global console_readline
global ps2_try_getc
extern usb2ps2_poll
extern usb2ps2_kbd_byte
extern g_cancel_requested
global pit_delay_us
global timer_init
global timer_ns
global qemu_shutdown
global machine_reboot
global check_reboot_key
global g_tsc_hz
global g_tsc_mhz
global g_vga_base

extern g_boot_tsc
extern g_smp_apic_base
extern fb_draw_cell
extern fb_redraw
extern g_fb_on

; ============================================================================
; 1. COM1 Serial Driver (0x3F8, 115200 8N1)
; ============================================================================
serial_init:
    mov     dx, COM1_IER
    xor     al, al
    out     dx, al                      ; Disable interrupts

    mov     dx, COM1_LCR
    mov     al, 0x80                    ; Enable DLAB
    out     dx, al

    mov     dx, COM1_PORT
    mov     al, 0x01                    ; Divisor low = 1 (115200 baud)
    out     dx, al
    mov     dx, COM1_IER
    xor     al, al                      ; Divisor high = 0
    out     dx, al

    mov     dx, COM1_LCR
    mov     al, 0x03                    ; 8 bits, no parity, 1 stop bit, DLAB=0
    out     dx, al

    mov     dx, COM1_FCR
    mov     al, 0xC7                    ; Enable FIFO, clear TX/RX, 14-byte thresh
    out     dx, al

    mov     dx, COM1_MCR
    mov     al, 0x03                    ; DTR + RTS
    out     dx, al
    ret

; void serial_putc(uint8 al) — preserves rdi, rsi, rdx? No, clobbers dx, r8b, al.
; Actually let's follow clean reg discipline: input in dil OR al; provide serial_putc(al)
; Wait: boot.asm calls `mov al, 10; call serial_putc`, so take byte in AL and preserve rdi/rsi/rcx!
serial_putc:
    mov     r8b, al
    mov     dx, COM1_LSR
.wait:
    in      al, dx
    test    al, 0x20                    ; THRE (Transmit Holding Register Empty)
    jz      .wait
    mov     dx, COM1_PORT
    mov     al, r8b
    out     dx, al
    ret

; int32 serial_try_getc(void) -> eax = byte (0..255) or -1 if empty
; A received serial BREAK (LSR.BI) is reported as REBOOT_KEY.
serial_try_getc:
    mov     dx, COM1_LSR
    in      al, dx
    cmp     al, 0xFF                    ; floating bus: no UART (0xFF would read as BREAK = reboot key)
    je      .none
    test    al, 0x10                    ; BI (Break Interrupt)
    jnz     .brk
    test    al, 0x01                    ; DR (Data Ready)
    jz      .none
    mov     dx, COM1_PORT
    xor     eax, eax
    in      al, dx
    ret
.none:
    mov     eax, -1
    ret
.brk:
    mov     dx, COM1_PORT
    in      al, dx                      ; drain the NUL byte that goes with a BREAK
    mov     eax, REBOOT_KEY
    ret

; ============================================================================
; 2. VGA Text Mode Driver (0xB8000, 80x25)
; ============================================================================

; void vga_clear(uint8 attr in dil)
vga_clear:
    mov     [rel vga_attr], dil
    mov     dword [rel vga_row], 0
    mov     dword [rel vga_col], 0
    mov     dword [rel utf8_rem], 0
    mov     dword [rel utf8_cp], 0

    movzx   eax, dil
    shl     eax, 8
    or      eax, 0x20                   ; space + attr
    mov     edx, eax
    shl     eax, 16
    or      eax, edx                    ; 2 cells in eax
    mov     rdi, [rel g_vga_base]
    mov     ecx, (VGA_COLS * VGA_ROWS) / 2
    rep     stosd
    cmp     byte [rel g_fb_on], 0
    je      vga_update_cursor
    jmp     fb_redraw

; void vga_set_color(uint8 attr in dil)
vga_set_color:
    mov     [rel vga_attr], dil
    ret

; Internal: update hardware VGA cursor via CRTC 0x3D4/0x3D5
vga_update_cursor:
    cmp     byte [rel g_fb_on], 0
    jne     .ret
    cmp     byte [rel scrollback_saved], 0
    je      .show_cursor
    cmp     byte [rel scrollback_cursor_hidden], 0
    jne     .ret
    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0A
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    in      al, dx
    or      al, 0x20
    out     dx, al
    mov     byte [rel scrollback_cursor_hidden], 1
    ret
.show_cursor:
    cmp     byte [rel scrollback_cursor_hidden], 0
    je      .position_cursor
    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0A
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    in      al, dx
    and     al, 0xDF
    out     dx, al
    mov     byte [rel scrollback_cursor_hidden], 0
.position_cursor:
    mov     eax, [rel vga_row]
    imul    eax, eax, VGA_COLS
    add     eax, [rel vga_col]
    mov     ecx, eax

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0F                    ; Cursor Location Low
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, cl
    out     dx, al

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0E                    ; Cursor Location High
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, ch
    out     dx, al
.ret:
    ret

; Internal: scroll VGA screen up by 1 line
vga_scroll:
    call    scrollback_save_top
    push    rdi
    push    rsi
    push    rcx
    mov     rdi, [rel g_vga_base]
    lea     rsi, [rdi + VGA_COLS * 2]
    mov     ecx, ((VGA_ROWS - 1) * VGA_COLS) / 2
    rep     movsd

    ; Clear bottom row with current attribute
    movzx   eax, byte [rel vga_attr]
    shl     eax, 8
    or      eax, 0x20
    mov     edx, eax
    shl     eax, 16
    or      eax, edx
    mov     ecx, VGA_COLS / 2
    rep     stosd
    mov     dword [rel vga_row], VGA_ROWS - 1
    cmp     byte [rel g_fb_on], 0
    je      .no_fb
    call    fb_redraw
.no_fb:
    pop     rcx
    pop     rsi
    pop     rdi
    ret

; Save the row that is about to scroll off the top of the live console.
scrollback_save_top:
    push    rax
    push    rbx
    push    rcx
    push    rdi
    push    rsi
    mov     eax, [rel scrollback_head]
    imul    eax, VGA_COLS * 2
    lea     rdi, [rel scrollback_buf]
    add     rdi, rax
    mov     rsi, [rel g_vga_base]
    mov     ecx, VGA_COLS
    cld
    rep     movsw
    mov     eax, [rel scrollback_head]
    inc     eax
    and     eax, SCROLLBACK_MASK
    mov     [rel scrollback_head], eax
    mov     eax, [rel scrollback_count]
    cmp     eax, SCROLLBACK_LINES
    jae     .saved
    inc     eax
    mov     [rel scrollback_count], eax
.saved:
    pop     rsi
    pop     rdi
    pop     rcx
    pop     rbx
    pop     rax
    ret

; PageUp/PageDown are consumed by the line editor and do not alter its text.
scrollback_page_up:
    mov     eax, [rel scrollback_count]
    test    eax, eax
    jz      .ret
    mov     edx, [rel scrollback_view]
    add     edx, VGA_ROWS - 1
    cmp     edx, eax
    jbe     .store
    mov     edx, eax
.store:
    mov     [rel scrollback_view], edx
    call    scrollback_redraw
.ret:
    ret

scrollback_page_down:
    mov     eax, [rel scrollback_view]
    test    eax, eax
    jz      .ret
    cmp     eax, VGA_ROWS - 1
    ja      .subtract
    xor     eax, eax
    jmp     .store
.subtract:
    sub     eax, VGA_ROWS - 1
.store:
    mov     [rel scrollback_view], eax
    call    scrollback_redraw
.ret:
    ret

; Display history_count - view rows before the live bottom. Keep a private
; snapshot of the live screen so paging never destroys the current prompt.
scrollback_redraw:
    cmp     dword [rel scrollback_view], 0
    jne     .draw_history
    jmp     scrollback_follow_live
.draw_history:
    cmp     byte [rel scrollback_saved], 0
    jne     .have_live_copy
    push    rcx
    push    rdi
    push    rsi
    mov     rsi, [rel g_vga_base]
    lea     rdi, [rel scrollback_live_buf]
    mov     ecx, VGA_COLS * VGA_ROWS
    cld
    rep     movsw
    pop     rsi
    pop     rdi
    pop     rcx
    mov     byte [rel scrollback_saved], 1
.have_live_copy:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, [rel g_vga_base]
    mov     ebx, [rel scrollback_count]
    mov     r14d, [rel scrollback_head]
    sub     r14d, ebx
    and     r14d, SCROLLBACK_MASK  ; oldest saved row
    mov     r13d, ebx
    sub     r13d, [rel scrollback_view] ; first row in the combined history
    xor     r12d, r12d              ; output row
.row_lp:
    cmp     r12d, VGA_ROWS
    jae     .rows_done
    mov     eax, r13d
    cmp     eax, ebx
    jb      .from_ring
    sub     eax, ebx
    imul    eax, VGA_COLS * 2
    lea     rsi, [rel scrollback_live_buf]
    add     rsi, rax
    jmp     .copy_row
.from_ring:
    add     eax, r14d
    and     eax, SCROLLBACK_MASK
    imul    eax, VGA_COLS * 2
    lea     rsi, [rel scrollback_buf]
    add     rsi, rax
.copy_row:
    mov     eax, r12d
    imul    eax, VGA_COLS * 2
    lea     rdi, [r15 + rax]
    mov     ecx, VGA_COLS
    cld
    rep     movsw
    inc     r12d
    inc     r13d
    jmp     .row_lp
.rows_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    cmp     byte [rel g_fb_on], 0
    je      .cursor
    call    fb_redraw
.cursor:
    call    vga_update_cursor
    ret

; Restore the live prompt/screen when the user reaches the bottom or new output
; starts arriving. The scrollback ring itself remains intact.
scrollback_follow_live:
    mov     dword [rel scrollback_view], 0
    cmp     byte [rel scrollback_saved], 0
    je      .cursor
    push    rcx
    push    rdi
    push    rsi
    lea     rsi, [rel scrollback_live_buf]
    mov     rdi, [rel g_vga_base]
    mov     ecx, VGA_COLS * VGA_ROWS
    cld
    rep     movsw
    pop     rsi
    pop     rdi
    pop     rcx
    mov     byte [rel scrollback_saved], 0
    cmp     byte [rel g_fb_on], 0
    je      .cursor
    call    fb_redraw
.cursor:
    call    vga_update_cursor
    ret

; Internal: move the text cursor to column 0 of the next row (scrolling if
; needed). Used by the word-wrap path.
vga_next_line:
    mov     dword [rel vga_col], 0
    mov     eax, [rel vga_row]
    inc     eax
    cmp     eax, VGA_ROWS
    jb      .store
    call    vga_scroll
    ret
.store:
    mov     [rel vga_row], eax
    ret

; Internal: word-wrap helper, called just before drawing a non-space glyph in
; the last usable column (VGA_COLS - 2). If a word is already in progress on
; this row it is copied out, blanked and redrawn on the next row, so words are
; never split across the right edge. Spaces still break lines normally, and a
; word wider than the row falls back to a hard wrap. Preserves al.
vga_word_wrap:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9

    mov     r9d, [rel vga_col]          ; column the incoming glyph would use
    test    r9d, r9d
    jz      .done
    lea     r8d, [r9d - 1]              ; last column already drawn

    mov     eax, [rel vga_row]
    imul    eax, eax, VGA_COLS
    mov     rdi, [rel g_vga_base]       ; VGA text memory or the fbcon shadow
    lea     rsi, [rdi + rax*2]
    movzx   edx, word [rsi + r8*2]
    cmp     dl, ' '
    je      .start_new_word

    ; Walk back to the first character of the word in progress.
    mov     ecx, r8d
.find_start:
    test    ecx, ecx
    jz      .done                       ; word fills the row: let it hard-wrap
    dec     ecx
    movzx   edx, word [rsi + rcx*2]
    cmp     dl, ' '
    jne     .find_start
    inc     ecx                         ; first column of the word

    ; Copy the word out of video memory and blank it on the current row.
    lea     rdi, [rel vga_wrap_buf]
    xor     ebx, ebx
.copy:
    movzx   edx, word [rsi + rcx*2]
    mov     [rdi + rbx], dl
    mov     dl, ' '
    mov     dh, [rel vga_attr]
    mov     [rsi + rcx*2], dx
    push    rcx
    add     ecx, eax                    ; cell index = row * VGA_COLS + column
    call    vga_cell_touched            ; repaint the blanked cell (fbcon only)
    pop     rcx
    inc     ebx
    inc     ecx
    cmp     ecx, r9d
    jb      .copy

    ; Drop to the next row and redraw the whole word there.
    call    vga_next_line
    xor     ecx, ecx
.reemit:
    cmp     ecx, ebx
    jae     .done
    movzx   eax, byte [rdi + rcx]
    push    rcx
    push    rdi
    call    vga_emit_ascii
    pop     rdi
    pop     rcx
    inc     ecx
    jmp     .reemit

.start_new_word:
    ; Previous cell is a space, so the incoming glyph begins a new word.
    ; Start that word on a fresh row instead of stranding one letter here.
    call    vga_next_line

.done:
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; Internal: emit a single ASCII byte (al) to VGA text buffer
vga_emit_ascii:
    cmp     al, 10                      ; '\n'
    je      .newline
    cmp     al, 13                      ; '\r'
    je      .cr
    cmp     al, 8                       ; '\b'
    je      .bs
    cmp     al, 9                       ; '\t'
    je      .tab

    ; Printable ASCII or an explicitly mapped CP437 glyph
    cmp     al, 0x20
    jb      .ret

    ; Word wrap: if the next non-space glyph would land in the last usable
    ; column, move the word it belongs to down as a whole instead of leaving
    ; a fragment at the right edge ("crops" must not become "c" + "rops").
    cmp     byte [rel line_edit_active], 0
    jne     .no_word_wrap
    cmp     al, ' '
    je      .no_word_wrap
    cmp     dword [rel vga_col], VGA_COLS - 2
    jne     .no_word_wrap
    call    vga_word_wrap
.no_word_wrap:

    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, [rel vga_col]
    mov     ah, [rel vga_attr]
    mov     rdx, [rel g_vga_base]
    mov     [rdx + rcx*2], ax
    call    vga_cell_touched

    mov     eax, [rel vga_col]
    inc     eax
    ; Keep the last 9-pixel VGA cell free: it ends exactly on the
    ; active-display edge, so the final glyph sits on the screen border and
    ; is the first thing lost to scaled/cropped captures (noVNC, QEMU zoom,
    ; screen recordings). The boot banner already leaves the same margin.
    cmp     eax, VGA_COLS - 1
    jb      .store_col
    xor     eax, eax
    mov     [rel vga_col], eax
    jmp     .advance_row
.store_col:
    mov     [rel vga_col], eax
    ret

.cr:
    mov     dword [rel vga_col], 0
    ret

.bs:
    mov     eax, [rel vga_col]
    test    eax, eax
    jz      .ret
    dec     eax
    mov     [rel vga_col], eax
    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, eax
    mov     ah, [rel vga_attr]
    mov     al, ' '
    mov     rdx, [rel g_vga_base]
    mov     [rdx + rcx*2], ax
    call    vga_cell_touched
    ret

.tab:
    mov     al, ' '
    call    vga_emit_ascii
    mov     eax, [rel vga_col]
    test    eax, 3
    jnz     .tab
    ret

.newline:
    mov     dword [rel vga_col], 0
.advance_row:
    mov     eax, [rel vga_row]
    inc     eax
    cmp     eax, VGA_ROWS
    jb      .store_row
    call    vga_scroll
    ret
.store_row:
    mov     [rel vga_row], eax
.ret:
    ret

; Internal: redraw cell ecx on the framebuffer console (no-op in VGA text mode)
vga_cell_touched:
    cmp     byte [rel g_fb_on], 0
    je      .ret
    call    fb_draw_cell
.ret:
    ret

; void vga_putc_utf8(uint8 byte in dil)
; Streams UTF-8 bytes cleanly onto VGA text mode:
;   - ASCII passes straight through
;   - Cyrillic (U+0410..U+044F, U+0401, U+0451) transliterates cleanly to ASCII
;   - Common Unicode dashes/quotes map to '-', '\'', '"'
;   - Other non-ASCII renders as '?' (COM1 serial ALWAYS gets raw UTF-8!)
vga_putc_utf8:
    cmp     dword [rel scrollback_view], 0
    je      .view_live
    push    rdi
    call    scrollback_follow_live
    pop     rdi
.view_live:
    movzx   eax, dil
    cmp     eax, 0x80
    jb      .ascii_fast

    ; Continuation byte 10xxxxxx?
    mov     ecx, eax
    and     ecx, 0xC0
    cmp     ecx, 0x80
    je      .cont

    ; Leading byte of multi-byte UTF-8 sequence
    cmp     eax, 0xE0
    jb      .lead2
    cmp     eax, 0xF0
    jb      .lead3
    ; 4-byte sequence
    and     eax, 0x07
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 3
    ret
.lead3:
    and     eax, 0x0F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 2
    ret
.lead2:
    and     eax, 0x1F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 1
    ret

.cont:
    mov     ecx, [rel utf8_rem]
    test    ecx, ecx
    jz      .ret
    mov     edx, [rel utf8_cp]
    shl     edx, 6
    and     eax, 0x3F
    or      edx, eax
    mov     [rel utf8_cp], edx
    dec     ecx
    mov     [rel utf8_rem], ecx
    jnz     .ret

    ; Complete Unicode codepoint in edx!
    ; Map Cyrillic U+0410..U+044F -> single ASCII translit char
    cmp     edx, 0x0401                 ; 'Ё'
    je      .emit_E
    cmp     edx, 0x0451                 ; 'ё'
    je      .emit_e
    cmp     edx, 0x0410
    jb      .chk_punct
    cmp     edx, 0x044F
    ja      .chk_punct
    sub     edx, 0x0410
    lea     rax, [rel cyr_ascii_tbl]
    movzx   eax, byte [rax + rdx]
    jmp     vga_emit_ascii

.chk_punct:
    cmp     edx, 0x2013                 ; en-dash
    je      .emit_dash
    cmp     edx, 0x2014                 ; em-dash
    je      .emit_dash
    cmp     edx, 0x2018                 ; left single quote
    je      .emit_sq
    cmp     edx, 0x2019                 ; right single quote
    je      .emit_sq
    cmp     edx, 0x201C                 ; left double quote
    je      .emit_dq
    cmp     edx, 0x201D                 ; right double quote
    je      .emit_dq
    cmp     edx, 0x2022                 ; bullet
    je      .emit_star
    ; Latin glyphs use CP437 in BIOS VGA text mode; the framebuffer font is
    ; ASCII-only, so it receives a readable approximation instead.
    cmp     edx, 0x00F1                 ; ñ
    je      .emit_latam_n
    cmp     edx, 0x00D1                 ; Ñ
    je      .emit_latam_N
    cmp     edx, 0x00A1                 ; ¡
    je      .emit_latam_bang
    cmp     edx, 0x00BF                 ; ¿
    je      .emit_latam_question
    cmp     edx, 0x00B0                 ; °
    je      .emit_latam_degree
    cmp     edx, 0x00E1                 ; á
    je      .emit_latam_a
    cmp     edx, 0x00E9                 ; é
    je      .emit_latam_e
    cmp     edx, 0x00ED                 ; í
    je      .emit_latam_i
    cmp     edx, 0x00F3                 ; ó
    je      .emit_latam_o
    cmp     edx, 0x00FA                 ; ú
    je      .emit_latam_u
    cmp     edx, 0x00FC                 ; ü
    je      .emit_latam_u
    cmp     edx, 0x00C1                 ; Á
    je      .emit_latam_A
    cmp     edx, 0x00C9                 ; É
    je      .emit_latam_E
    cmp     edx, 0x00CD                 ; Í
    je      .emit_latam_I
    cmp     edx, 0x00D3                 ; Ó
    je      .emit_latam_O
    cmp     edx, 0x00DA                 ; Ú
    je      .emit_latam_U
    cmp     edx, 0x00DC                 ; Ü
    je      .emit_latam_U
    mov     al, '?'
    jmp     vga_emit_ascii

.emit_E:    mov al, 'E'
            jmp vga_emit_ascii
.emit_e:    mov al, 'e'
            jmp vga_emit_ascii
.emit_latam_n:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_n
    mov     al, 0xA4
    jmp     vga_emit_ascii
.emit_latam_N:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_N
    mov     al, 0xA5
    jmp     vga_emit_ascii
.emit_latam_bang:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_bang
    mov     al, 0xAD
    jmp     vga_emit_ascii
.emit_latam_question:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_question
    mov     al, 0xA8
    jmp     vga_emit_ascii
.emit_latam_degree:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_o
    mov     al, 0xF8
    jmp     vga_emit_ascii
.emit_latam_a:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_a
    mov     al, 0xA0
    jmp     vga_emit_ascii
.emit_latam_e:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_e
    mov     al, 0x82
    jmp     vga_emit_ascii
.emit_latam_i:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_i
    mov     al, 0xA1
    jmp     vga_emit_ascii
.emit_latam_o:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_o
    mov     al, 0xA2
    jmp     vga_emit_ascii
.emit_latam_u:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_u
    mov     al, 0xA3
    jmp     vga_emit_ascii
.emit_latam_A:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_A
    mov     al, 0xB5
    jmp     vga_emit_ascii
.emit_latam_E:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_E
    mov     al, 0x90
    jmp     vga_emit_ascii
.emit_latam_I:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_I
    mov     al, 0xD6
    jmp     vga_emit_ascii
.emit_latam_O:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_O
    mov     al, 0xE0
    jmp     vga_emit_ascii
.emit_latam_U:
    cmp     byte [rel g_fb_on], 0
    jne     .emit_e_ascii_U
    mov     al, 0xE9
    jmp     vga_emit_ascii
.emit_e_ascii_n:       mov al, 'n'
                       jmp vga_emit_ascii
.emit_e_ascii_N:       mov al, 'N'
                       jmp vga_emit_ascii
.emit_e_ascii_bang:    mov al, '!'
                       jmp vga_emit_ascii
.emit_e_ascii_question: mov al, '?'
                       jmp vga_emit_ascii
.emit_e_ascii_o:       mov al, 'o'
                       jmp vga_emit_ascii
.emit_e_ascii_a:       mov al, 'a'
                       jmp vga_emit_ascii
.emit_e_ascii_e:       mov al, 'e'
                       jmp vga_emit_ascii
.emit_e_ascii_i:       mov al, 'i'
                       jmp vga_emit_ascii
.emit_e_ascii_u:       mov al, 'u'
                       jmp vga_emit_ascii
.emit_e_ascii_A:       mov al, 'A'
                       jmp vga_emit_ascii
.emit_e_ascii_E:       mov al, 'E'
                       jmp vga_emit_ascii
.emit_e_ascii_I:       mov al, 'I'
                       jmp vga_emit_ascii
.emit_e_ascii_O:       mov al, 'O'
                       jmp vga_emit_ascii
.emit_e_ascii_U:       mov al, 'U'
                       jmp vga_emit_ascii
.emit_dash: mov al, '-'
            jmp vga_emit_ascii
.emit_sq:   mov al, "'"
            jmp vga_emit_ascii
.emit_dq:   mov al, '"'
            jmp vga_emit_ascii
.emit_star: mov al, '*'
            jmp vga_emit_ascii

.ascii_fast:
    mov     dword [rel utf8_rem], 0
    jmp     vga_emit_ascii
.ret:
    ret

; ============================================================================
; Unified Console Output (COM1 Raw UTF-8 + VGA Text Mode)
; ============================================================================

; void console_putc(uint8 ch in dil)
console_putc:
    push    rbx
    mov     bl, dil
    mov     al, bl
    call    serial_putc
    movzx   edi, bl
    call    vga_putc_utf8
    call    vga_update_cursor
    pop     rbx
    ret

; void console_write(const void *buf in rdi, uint64 len in rsi)
; Batches VGA CRTC hardware cursor update to once per write (4x fewer KVM exits).
console_write:
    cmp     byte [rel md_active], 0
    jne     md_console_feed
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    movzx   eax, byte [r12 + rbx]
    push    rax
    call    serial_putc
    pop     rdi
    call    vga_putc_utf8
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     r13
    pop     r12
    pop     rbx
    ret

; Markdown output is enabled only while assistant tokens are streamed.
console_md_begin:
    mov     qword [rel md_line_len], 0
    mov     byte [rel md_active], 1
    ret

; dil=1 keeps an unfinished fenced block so /more can continue it.
console_md_end:
    push    rbx
    mov     bl, dil
    cmp     qword [rel md_line_len], 0
    je      .finish_fence
    xor     edx, edx
    cmp     byte [rel md_in_code], 0
    je      .flush_partial
    mov     edx, 1                      ; keep the code gutter on its own line
.flush_partial:
    call    md_render_line
.finish_fence:
    cmp     byte [rel md_in_code], 0
    je      .disable
    test    bl, bl
    jnz     .disable
    mov     dil, 0x1F
    call    vga_set_color
    lea     rsi, [rel md_fence_close]
.close_lp:
    movzx   edi, byte [rsi]
    test    dil, dil
    jz      .closed
    call    md_emit_char
    inc     rsi
    jmp     .close_lp
.closed:
    mov     dil, 10
    call    md_emit_char
    mov     byte [rel md_in_code], 0
.disable:
    mov     byte [rel md_active], 0
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    call    vga_update_cursor
    pop     rbx
    ret

; Buffer one line at a time so Markdown delimiters may cross token boundaries.
md_console_feed:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.feed_lp:
    cmp     rbx, r13
    jae     .feed_done
    movzx   eax, byte [r12 + rbx]
    inc     rbx
    cmp     al, 13
    je      .feed_lp
    cmp     al, 10
    je      .line_end
    cmp     qword [rel md_line_len], 1024
    jb      .store
    push    rax
    xor     edx, edx
    call    md_render_line
    pop     rax
.store:
    mov     rcx, [rel md_line_len]
    lea     rdx, [rel md_line_buf]
    mov     [rdx + rcx], al
    inc     rcx
    mov     [rel md_line_len], rcx
    jmp     .feed_lp
.line_end:
    mov     edx, 1
    call    md_render_line
    jmp     .feed_lp
.feed_done:
    call    vga_update_cursor
    pop     r13
    pop     r12
    pop     rbx
    ret

; Render a complete line. edx=1 appends newline; edx=0 flushes a partial line.
md_render_line:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, md_line_buf
    mov     r13, [rel md_line_len]
    mov     r14d, edx
    mov     qword [rel md_line_len], 0
    test    r13, r13
    jnz     .check_fence
    test    r14d, r14d
    jz      .render_done

.check_fence:
    ; Opening/closing fenced code block at the start of a line.
    cmp     r13, 3
    jb      .not_fence
    cmp     byte [r12], 0x60
    jne     .not_fence
    cmp     byte [r12 + 1], 0x60
    jne     .not_fence
    cmp     byte [r12 + 2], 0x60
    jne     .not_fence
    cmp     byte [rel md_in_code], 0
    jne     .fence_close
    mov     byte [rel md_in_code], 1
    mov     dil, 0x1F
    call    vga_set_color
    lea     rsi, [rel md_fence_open]
.fence_open_prefix:
    movzx   edi, byte [rsi]
    test    dil, dil
    jz      .fence_open_language
    call    md_emit_char
    inc     rsi
    jmp     .fence_open_prefix
.fence_open_language:
    cmp     r13, 3
    jne     .fence_lang
    lea     rsi, [rel md_fence_default]
.fence_default_lp:
    movzx   edi, byte [rsi]
    test    dil, dil
    jz      .fence_suffix
    call    md_emit_char
    inc     rsi
    jmp     .fence_default_lp
.fence_lang:
    mov     ebx, 3
.fence_lang_lp:
    cmp     rbx, r13
    jae     .fence_suffix
    movzx   edi, byte [r12 + rbx]
    call    md_emit_char
    inc     rbx
    jmp     .fence_lang_lp
.fence_suffix:
    lea     rsi, [rel md_fence_suffix]
.fence_suffix_lp:
    movzx   edi, byte [rsi]
    test    dil, dil
    jz      .fence_line_end
    call    md_emit_char
    inc     rsi
    jmp     .fence_suffix_lp
.fence_line_end:
    mov     dil, 10
    call    md_emit_char
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    jmp     .render_done

.fence_close:
    mov     byte [rel md_in_code], 0
    mov     dil, 0x1F
    call    vga_set_color
    lea     rsi, [rel md_fence_close]
.fence_close_lp:
    movzx   edi, byte [rsi]
    test    dil, dil
    jz      .fence_close_nl
    call    md_emit_char
    inc     rsi
    jmp     .fence_close_lp
.fence_close_nl:
    mov     dil, 10
    call    md_emit_char
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    jmp     .render_done

.not_fence:
    cmp     byte [rel md_in_code], 0
    je      .normal_line
    mov     dil, 0x1F
    call    vga_set_color
    mov     dil, '|'
    call    md_emit_char
    mov     dil, ' '
    call    md_emit_char
    xor     ebx, ebx
.code_lp:
    cmp     rbx, r13
    jae     .code_end
    movzx   edi, byte [r12 + rbx]
    call    md_emit_char
    inc     rbx
    jmp     .code_lp
.code_end:
    test    r14d, r14d
    jz      .code_reset
    mov     dil, 10
    call    md_emit_char
.code_reset:
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    jmp     .render_done

.normal_line:
    xor     r15d, r15d                ; first visible byte
    mov     ebp, VGA_ATTR_WHITE       ; base color
    ; Strip one to six heading marks and color the heading.
    xor     ebx, ebx
.heading_count:
    cmp     rbx, 6
    jae     .heading_check
    cmp     rbx, r13
    jae     .heading_check
    cmp     byte [r12 + rbx], '#'
    jne     .heading_check
    inc     rbx
    jmp     .heading_count
.heading_check:
    test    rbx, rbx
    jz      .bullet_check
    cmp     rbx, r13
    jae     .bullet_check
    cmp     byte [r12 + rbx], ' '
    jne     .bullet_check
    lea     r15, [rbx + 1]
    mov     ebp, VGA_ATTR_YELLOW
    jmp     .normal_render
.bullet_check:
    cmp     r13, 2
    jb      .normal_render
    cmp     byte [r12 + 1], ' '
    jne     .normal_render
    cmp     byte [r12], '-'
    je      .bullet_found
    cmp     byte [r12], '*'
    je      .bullet_found
    cmp     byte [r12], '+'
    jne     .normal_render
.bullet_found:
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     dil, '*'
    call    md_emit_char
    mov     dil, ' '
    call    md_emit_char
    mov     r15d, 2

.normal_render:
    mov     dil, bpl
    call    vga_set_color
    mov     byte [rel md_inline_code], 0
    mov     byte [rel md_inline_bold], 0
.normal_lp:
    cmp     r15, r13
    jae     .normal_end
    movzx   eax, byte [r12 + r15]
    cmp     al, 0x60
    jne     .bold_check
    xor     byte [rel md_inline_code], 1
    mov     dil, VGA_ATTR_CYAN
    cmp     byte [rel md_inline_code], 0
    jne     .inline_color
    mov     dil, bpl
.inline_color:
    call    vga_set_color
    inc     r15
    jmp     .normal_lp
.bold_check:
    cmp     byte [rel md_inline_code], 0
    jne     .emit_normal_char
    cmp     al, '*'
    jne     .underscore_check
    lea     rdx, [r15 + 1]
    cmp     rdx, r13
    jae     .emit_normal_char
    cmp     byte [r12 + rdx], '*'
    jne     .emit_normal_char
    xor     byte [rel md_inline_bold], 1
    mov     dil, VGA_ATTR_YELLOW
    cmp     byte [rel md_inline_bold], 0
    jne     .inline_bold_color
    mov     dil, bpl
.inline_bold_color:
    call    vga_set_color
    add     r15, 2
    jmp     .normal_lp
.underscore_check:
    cmp     al, '_'
    jne     .emit_normal_char
    lea     rdx, [r15 + 1]
    cmp     rdx, r13
    jae     .emit_normal_char
    cmp     byte [r12 + rdx], '_'
    jne     .emit_normal_char
    xor     byte [rel md_inline_bold], 1
    mov     dil, VGA_ATTR_YELLOW
    cmp     byte [rel md_inline_bold], 0
    jne     .inline_underscore_color
    mov     dil, bpl
.inline_underscore_color:
    call    vga_set_color
    add     r15, 2
    jmp     .normal_lp
.emit_normal_char:
    movzx   edi, byte [r12 + r15]
    call    md_emit_char
    inc     r15
    jmp     .normal_lp
.normal_end:
    test    r14d, r14d
    jz      .normal_reset
    mov     dil, 10
    call    md_emit_char
.normal_reset:
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color

.render_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

md_emit_char:
    push    rbx
    mov     bl, dil
    mov     al, bl
    call    serial_putc
    movzx   edi, bl
    call    vga_putc_utf8
    pop     rbx
    ret

; void console_write_cstr(const char *s in rdi)
console_write_cstr:
    push    rbx
    mov     rbx, rdi
.lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done
    push    rax
    call    serial_putc
    pop     rdi
    call    vga_putc_utf8
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     rbx
    ret

; ============================================================================
; 3. PS/2 Keyboard Driver (0x60 / 0x64 polling, Scancode Set 1 -> ASCII)
; ============================================================================

; int32 ps2_try_getc(void) -> eax = ASCII, synthetic key, or -1 if no key
ps2_try_getc:
    in      al, PS2_STATUS
    cmp     al, 0xFF                    ; floating bus: no i8042 on the board
    je      .try_usb
    test    al, 0x01                    ; Output buffer full?
    jz      .try_usb
    test    al, 0x20                    ; Mouse data? Skip
    jnz     .drain_none

    xor     eax, eax
    in      al, PS2_DATA

.decode:                                ; al = scancode set 1 byte (i8042 or usb2ps2)
    ; Track E0 for navigation, Delete and right Alt (AltGr).
    cmp     al, 0xE0
    je      .ext_prefix
    cmp     al, 0xE1
    je      .e1_prefix
    cmp     byte [rel ps2_extended], 0
    je      .normal_scancode
    mov     byte [rel ps2_extended], 0
    cmp     al, 0x38                    ; E0 38: right Alt / AltGr make
    je      .altgr_on
    cmp     al, 0xB8                    ; E0 B8: right Alt / AltGr break
    je      .altgr_off
    cmp     al, 0x48                    ; E0 48: Up make
    je      .key_up
    cmp     al, 0x50                    ; E0 50: Down make
    je      .key_down
    cmp     al, 0x4B                    ; E0 4B: Left make
    je      .key_left
    cmp     al, 0x4D                    ; E0 4D: Right make
    je      .key_right
    cmp     al, 0x47                    ; E0 47: Home make
    je      .key_home
    cmp     al, 0x4F                    ; E0 4F: End make
    je      .key_end
    cmp     al, 0x53                    ; E0 53: Delete make
    je      .key_delete
    cmp     al, 0x49                    ; E0 49: PageUp make
    je      .key_pageup
    cmp     al, 0x51                    ; E0 51: PageDown make
    je      .key_pagedown
    jmp     .none                      ; ignore other extended keys and releases
.ext_prefix:
    mov     byte [rel ps2_extended], 1
    jmp     .none
.e1_prefix:
    mov     byte [rel ps2_extended], 0
    jmp     .none
.key_up:
    mov     eax, KEY_UP
    ret
.key_down:
    mov     eax, KEY_DOWN
    ret
.key_left:
    mov     eax, KEY_LEFT
    ret
.key_right:
    mov     eax, KEY_RIGHT
    ret
.key_home:
    mov     eax, KEY_HOME
    ret
.key_end:
    mov     eax, KEY_END
    ret
.key_delete:
    mov     eax, KEY_DELETE
    ret
.key_pageup:
    mov     eax, KEY_PAGEUP
    ret
.key_pagedown:
    mov     eax, KEY_PAGEDOWN
    ret
.altgr_on:
    mov     byte [rel ps2_altgr], 1
    jmp     .none
.altgr_off:
    mov     byte [rel ps2_altgr], 0
    jmp     .none
.normal_scancode:

    ; Track Left/Right Shift make & break
    cmp     al, 0x2A                    ; LShift make
    je      .shift_on
    cmp     al, 0x36                    ; RShift make
    je      .shift_on
    cmp     al, 0xAA                    ; LShift break
    je      .shift_off
    cmp     al, 0xB6                    ; RShift break
    je      .shift_off

    ; Ignore other key releases (bit 7 set)
    test    al, 0x80
    jnz     .none

    ; The Toshiba's keyboard is Latin-American (latam, nodeadkeys).
    ; Return Unicode symbols as synthetic key codes so the line reader stores
    ; UTF-8 rather than confusing them with scan codes.
    cmp     al, 0x27                    ; AC10: ñ / Ñ
    je      .latam_n
    cmp     al, 0x0D                    ; AE12: ¿ / ¡
    je      .latam_inverted
    cmp     al, 0x28                    ; AC11: acute / diaeresis
    je      .latam_accent
    cmp     al, 0x29                    ; TLDE: | / degree
    je      .latam_degree
    cmp     byte [rel ps2_altgr], 0
    je      .latam_base
    cmp     al, 0x10                    ; AltGr+Q -> @
    je      .latam_at
.latam_base:

    ; Translate scancode -> ASCII
    cmp     byte [rel ps2_shift], 0
    jne     .use_shift
    lea     rdx, [rel ps2_tbl_norm]
    jmp     .lookup
.use_shift:
    lea     rdx, [rel ps2_tbl_shift]
.lookup:
    movzx   eax, byte [rdx + rax]
    test    eax, eax
    jz      .none
    ret

.latam_n:
    cmp     byte [rel ps2_shift], 0
    jne     .latam_n_upper
    mov     eax, KEY_LATAM_NTILDE
    ret
.latam_n_upper:
    mov     eax, KEY_LATAM_NTILDE_UP
    ret
.latam_inverted:
    cmp     byte [rel ps2_shift], 0
    jne     .latam_i_excl
    mov     eax, KEY_LATAM_IQUEST
    ret
.latam_i_excl:
    mov     eax, KEY_LATAM_IEXCL
    ret
.latam_accent:
    cmp     byte [rel ps2_shift], 0
    jne     .latam_diaeresis
    mov     eax, KEY_LATAM_ACUTE
    ret
.latam_diaeresis:
    mov     eax, KEY_LATAM_DIAERESIS
    ret
.latam_degree:
    cmp     byte [rel ps2_shift], 0
    jne     .latam_bar
    mov     eax, KEY_LATAM_DEGREE
    ret
.latam_bar:
    mov     eax, '|'
    ret
.latam_at:
    mov     eax, '@'
    ret

.shift_on:
    mov     byte [rel ps2_shift], 1
    jmp     .none
.shift_off:
    mov     byte [rel ps2_shift], 0
    jmp     .none
.try_usb:                               ; no i8042 byte: take one from the USB keyboard
    call    usb2ps2_poll
    call    usb2ps2_kbd_byte
    test    eax, eax
    jns     .decode
    jmp     .none
.drain_none:
    in      al, PS2_DATA
.none:
    mov     eax, -1
    ret

; ============================================================================
; Interactive Line Reader (polls COM1 Serial AND PS/2 Keyboard simultaneously)
; int64 console_readline(char *buf in rdi, uint64 max_len in rsi)
; Returns length >= 0 (NUL-terminated), or -1 on Ctrl-D (EOF).
; ============================================================================
console_readline:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; buf
    lea     r13, [rsi - 1]              ; max chars (leave room for NUL)
    xor     ebx, ebx                    ; len = 0
    xor     r14d, r14d                  ; cursor byte offset = 0
    mov     byte [rel line_edit_active], 1
    mov     byte [rel readline_dead_key], 0

.poll:
    call    serial_try_getc
    cmp     eax, -1
    jne     .got_char
    call    console_pending_pop
    cmp     eax, -1
    jne     .got_char
    call    ps2_try_getc
    cmp     eax, -1
    jne     .got_char
    pause
    jmp     .poll

.got_char:
    cmp     eax, KEY_PAGEUP
    je      .page_up
    cmp     eax, KEY_PAGEDOWN
    je      .page_down
    cmp     eax, KEY_UP
    je      .history_up
    cmp     eax, KEY_DOWN
    je      .history_down
    cmp     eax, KEY_LEFT
    je      .cursor_left
    cmp     eax, KEY_RIGHT
    je      .cursor_right
    cmp     eax, KEY_HOME
    je      .cursor_home
    cmp     eax, KEY_END
    je      .cursor_end
    cmp     eax, KEY_DELETE
    je      .cursor_delete
    cmp     eax, KEY_LATAM_NTILDE
    je      .insert_ntilde
    cmp     eax, KEY_LATAM_NTILDE_UP
    je      .insert_ntilde_upper
    cmp     eax, KEY_LATAM_IQUEST
    je      .insert_iquest
    cmp     eax, KEY_LATAM_IEXCL
    je      .insert_iexcl
    cmp     eax, KEY_LATAM_DEGREE
    je      .insert_degree
    cmp     eax, KEY_LATAM_ACUTE
    je      .set_dead_acute
    cmp     eax, KEY_LATAM_DIAERESIS
    je      .set_dead_diaeresis

    ; Compose Spanish accents: dead acute + vowel, or diaeresis + u.
    movzx   ecx, byte [rel readline_dead_key]
    test    ecx, ecx
    jz      .check_lf
    cmp     eax, 13                     ; let Enter emit a spacing accent below
    je      .check_lf
    cmp     eax, ' '
    je      .insert_spacing_accent
    cmp     ecx, 1
    jne     .compose_umlaut
    cmp     eax, 'a'
    je      .compose_a_acute
    cmp     eax, 'A'
    je      .compose_A_acute
    cmp     eax, 'e'
    je      .compose_e_acute
    cmp     eax, 'E'
    je      .compose_E_acute
    cmp     eax, 'i'
    je      .compose_i_acute
    cmp     eax, 'I'
    je      .compose_I_acute
    cmp     eax, 'o'
    je      .compose_o_acute
    cmp     eax, 'O'
    je      .compose_O_acute
    cmp     eax, 'u'
    je      .compose_u_acute
    cmp     eax, 'U'
    je      .compose_U_acute
    jmp     .clear_dead_and_continue
.compose_umlaut:
    cmp     eax, 'u'
    je      .compose_u_umlaut
    cmp     eax, 'U'
    je      .compose_U_umlaut
.clear_dead_and_continue:
    mov     byte [rel readline_dead_key], 0
    jmp     .check_lf
.insert_spacing_accent:
    cmp     ecx, 1
    jne     .insert_spacing_diaeresis
    lea     rsi, [rel utf8_acute_spacing]
    jmp     .append_utf8_and_poll
.insert_spacing_diaeresis:
    lea     rsi, [rel utf8_diaeresis_spacing]
    jmp     .append_utf8_and_poll
.compose_a_acute: lea rsi, [rel utf8_a_acute]
    jmp     .append_utf8_and_poll
.compose_A_acute: lea rsi, [rel utf8_A_acute]
    jmp     .append_utf8_and_poll
.compose_e_acute: lea rsi, [rel utf8_e_acute]
    jmp     .append_utf8_and_poll
.compose_E_acute: lea rsi, [rel utf8_E_acute]
    jmp     .append_utf8_and_poll
.compose_i_acute: lea rsi, [rel utf8_i_acute]
    jmp     .append_utf8_and_poll
.compose_I_acute: lea rsi, [rel utf8_I_acute]
    jmp     .append_utf8_and_poll
.compose_o_acute: lea rsi, [rel utf8_o_acute]
    jmp     .append_utf8_and_poll
.compose_O_acute: lea rsi, [rel utf8_O_acute]
    jmp     .append_utf8_and_poll
.compose_u_acute: lea rsi, [rel utf8_u_acute]
    jmp     .append_utf8_and_poll
.compose_U_acute: lea rsi, [rel utf8_U_acute]
    jmp     .append_utf8_and_poll
.compose_u_umlaut: lea rsi, [rel utf8_u_umlaut]
    jmp     .append_utf8_and_poll
.compose_U_umlaut: lea rsi, [rel utf8_U_umlaut]
    jmp     .append_utf8_and_poll
.insert_ntilde: lea rsi, [rel utf8_ntilde]
    jmp     .append_utf8_and_poll
.insert_ntilde_upper: lea rsi, [rel utf8_Ntilde]
    jmp     .append_utf8_and_poll
.insert_iquest: lea rsi, [rel utf8_iquest]
    jmp     .append_utf8_and_poll
.insert_iexcl: lea rsi, [rel utf8_iexcl]
    jmp     .append_utf8_and_poll
.insert_degree: lea rsi, [rel utf8_degree]
.append_utf8_and_poll:
    mov     byte [rel readline_dead_key], 0
    call    .append_utf8
    jmp     .poll
.set_dead_acute:
    mov     byte [rel readline_dead_key], 1
    jmp     .poll
.set_dead_diaeresis:
    mov     byte [rel readline_dead_key], 2
    jmp     .poll
.cursor_left:
    test    r14, r14
    jz      .poll
    call    .line_step_left
    jmp     .poll
.cursor_right:
    call    .line_step_right
    jmp     .poll
.cursor_home:
    test    r14, r14
    jz      .poll
    call    .line_step_left
    jmp     .cursor_home
.cursor_end:
    cmp     r14, rbx
    jae     .poll
    call    .line_step_right
    jmp     .cursor_end
.cursor_delete:
    call    .line_delete_at_cursor
    jmp     .poll

.check_lf:
    ; Ignore trailing '\n' right after '\r' from serial terminals.
    cmp     eax, 10
    jne     .not_lf_after_cr
    cmp     byte [rel last_was_cr], 0
    je      .enter
    mov     byte [rel last_was_cr], 0
    jmp     .poll
.page_up:
    call    scrollback_page_up
    jmp     .poll
.page_down:
    call    scrollback_page_down
    jmp     .poll
.history_up:
    cmp     dword [rel history_count], 0
    je      .poll
    cmp     dword [rel history_nav], 0
    jne     .history_up_again
    ; Keep the current line as a draft so Down can restore it.
    lea     rsi, [r12]
    lea     rdi, [rel history_draft]
    mov     rcx, rbx
    cld
    rep     movsb
    mov     byte [rdi], 0
    mov     dword [rel history_nav], 1
    jmp     .history_load
.history_up_again:
    mov     eax, [rel history_nav]
    cmp     eax, [rel history_count]
    jae     .poll
    inc     eax
    mov     [rel history_nav], eax
    jmp     .history_load

.history_down:
    mov     eax, [rel history_nav]
    test    eax, eax
    jz      .poll
    cmp     eax, 1
    jne     .history_down_older
    mov     dword [rel history_nav], 0
    lea     rsi, [rel history_draft]
    call    .line_replace
    jmp     .poll
.history_down_older:
    dec     eax
    mov     [rel history_nav], eax

.history_load:
    ; history_head points to the next free slot; nav=1 selects newest.
    mov     eax, [rel history_head]
    sub     eax, [rel history_nav]
    and     eax, 15
    imul    rax, LINE_BUF_SIZE
    lea     rsi, [rel history_buf]
    add     rsi, rax
    call    .line_replace
    jmp     .poll

.not_lf_after_cr:
    mov     byte [rel last_was_cr], 0

    cmp     eax, 13                     ; '\r'
    je      .got_cr
    cmp     eax, 4                      ; Ctrl-D (EOF)
    je      .got_eof
    cmp     eax, REBOOT_KEY             ; Ctrl-R / serial BREAK -> hard reset
    je      machine_reboot
    cmp     eax, 8                      ; Backspace
    je      .got_bs
    cmp     eax, 127                    ; DEL (Backspace over serial)
    je      .got_bs

    ; Accept printable ASCII & UTF-8 bytes >= 0x20
    cmp     eax, 0x20
    jb      .poll
    mov     [rel line_insert_byte], al
    mov     byte [rel line_insert_byte + 1], 0
    lea     rsi, [rel line_insert_byte]
    call    .line_insert_bytes
    jmp     .poll

.got_bs:
    mov     byte [rel readline_dead_key], 0
    test    r14, r14
    jz      .poll
    call    .line_step_left
    call    .line_delete_at_cursor
    jmp     .poll

.got_cr:
    mov     byte [rel last_was_cr], 1
.enter:
    ; A pending dead key followed by Enter emits its spacing accent.
    movzx   ecx, byte [rel readline_dead_key]
    test    ecx, ecx
    jz      .enter_no_dead
    cmp     ecx, 1
    jne     .enter_diaeresis
    lea     rsi, [rel utf8_acute_spacing]
    jmp     .enter_append_dead
.enter_diaeresis:
    lea     rsi, [rel utf8_diaeresis_spacing]
.enter_append_dead:
    mov     byte [rel readline_dead_key], 0
    call    .append_utf8
.enter_no_dead:
    ; Accept the complete input even if the caret was in its middle.
.enter_move_to_end:
    cmp     r14, rbx
    jae     .enter_at_end
    call    .line_step_right
    jmp     .enter_move_to_end
.enter_at_end:
    mov     byte [rel line_edit_active], 0
    mov     dword [rel history_nav], 0
    mov     byte [r12 + rbx], 0
    test    rbx, rbx
    jz      .history_saved
    lea     rsi, [r12]
    mov     eax, [rel history_head]
    imul    rax, LINE_BUF_SIZE
    lea     rdi, [rel history_buf]
    add     rdi, rax
    mov     rcx, rbx
    cld
    rep     movsb
    mov     eax, [rel history_head]
    imul    rax, LINE_BUF_SIZE
    lea     rdi, [rel history_buf]
    add     rdi, rax
    mov     byte [rdi + rbx], 0
    mov     eax, [rel history_head]
    inc     eax
    and     eax, 15
    mov     [rel history_head], eax
    cmp     dword [rel history_count], 16
    jae     .history_saved
    inc     dword [rel history_count]
.history_saved:
    mov     edi, 10
    call    console_putc
    mov     rax, rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Replace the editable line from a NUL-terminated string in rsi. The caret is
; placed at the end of the recalled line.
.line_replace:
    mov     [rel line_insert_src], rsi
    xor     ecx, ecx
.replace_measure:
    cmp     rcx, r13
    jae     .replace_measured
    mov     rsi, [rel line_insert_src]
    cmp     byte [rsi + rcx], 0
    je      .replace_measured
    inc     rcx
    jmp     .replace_measure
.replace_measured:
    mov     [rel line_insert_len], rcx
    ; Move to the start of the visible old line.
.replace_to_start:
    test    r14, r14
    jz      .replace_count_old
    call    .line_step_left
    jmp     .replace_to_start
.replace_count_old:
    xor     ecx, ecx
    xor     edx, edx
.replace_count_loop:
    cmp     rcx, rbx
    jae     .replace_clear
    movzx   eax, byte [r12 + rcx]
    and     eax, 0xC0
    cmp     eax, 0x80
    je      .replace_count_byte
    inc     rdx
.replace_count_byte:
    inc     rcx
    jmp     .replace_count_loop
.replace_clear:
    mov     [rel line_move_end], rdx
    mov     [rel line_redraw_glyphs], rdx
.replace_clear_loop:
    cmp     qword [rel line_redraw_glyphs], 0
    je      .replace_copy
    mov     edi, ' '
    call    console_putc
    dec     qword [rel line_redraw_glyphs]
    jmp     .replace_clear_loop
.replace_copy:
    ; Spaces left the screen cursor after the old text; return to its start.
    mov     qword [rel line_redraw_index], 0
.replace_back_loop:
    mov     rax, [rel line_redraw_index]
    cmp     rax, [rel line_move_end]
    jae     .replace_store
    call    .line_screen_left
    inc     qword [rel line_redraw_index]
    jmp     .replace_back_loop
.replace_store:
    mov     rcx, [rel line_insert_len]
    xor     rdx, rdx
.replace_copy_loop:
    cmp     rdx, rcx
    jae     .replace_draw
    mov     rsi, [rel line_insert_src]
    mov     al, [rsi + rdx]
    mov     [r12 + rdx], al
    inc     rdx
    jmp     .replace_copy_loop
.replace_draw:
    mov     rbx, [rel line_insert_len]
    mov     byte [r12 + rbx], 0
    xor     r14d, r14d
    mov     byte [rel line_clear_tail], 0
    call    .line_redraw_tail
.replace_to_end:
    cmp     r14, rbx
    jae     .replace_done
    call    .line_step_right
    jmp     .replace_to_end
.replace_done:
    ret

.append_utf8:
    jmp     .line_insert_bytes

; Insert the NUL-terminated byte string at the cursor, redraw the suffix, then
; return the display cursor to the insertion point.
.line_insert_bytes:
    push    r15
    push    rax
    mov     [rel line_insert_src], rsi
    xor     ecx, ecx
.insert_measure:
    mov     rsi, [rel line_insert_src]
    cmp     byte [rsi + rcx], 0
    je      .insert_measured
    inc     rcx
    jmp     .insert_measure
.insert_measured:
    test    rcx, rcx
    jz      .insert_done
    mov     [rel line_insert_len], rcx
    lea     rax, [rbx + rcx]
    cmp     rax, r13
    ja      .insert_done
    mov     dword [rel history_nav], 0

    ; Shift the byte tail backward so multibyte UTF-8 stays intact.
    mov     rdx, rbx
.insert_shift:
    cmp     rdx, r14
    jbe     .insert_copy
    dec     rdx
    mov     al, [r12 + rdx]
    mov     rcx, rdx
    add     rcx, [rel line_insert_len]
    mov     [r12 + rcx], al
    jmp     .insert_shift
.insert_copy:
    xor     ecx, ecx
.insert_copy_loop:
    cmp     rcx, [rel line_insert_len]
    jae     .insert_copy_done
    mov     rsi, [rel line_insert_src]
    mov     al, [rsi + rcx]
    mov     rdx, r14
    add     rdx, rcx
    mov     [r12 + rdx], al
    inc     rcx
    jmp     .insert_copy_loop
.insert_copy_done:
    mov     rax, [rel line_insert_len]
    add     rbx, rax
    add     r14, rax
    mov     byte [r12 + rbx], 0

    ; Echo just the inserted bytes at the current screen cursor.
    xor     ecx, ecx
.insert_echo:
    cmp     rcx, [rel line_insert_len]
    jae     .insert_redraw
    mov     rsi, [rel line_insert_src]
    movzx   edi, byte [rsi + rcx]
    push    rcx
    call    console_putc
    pop     rcx
    inc     rcx
    jmp     .insert_echo
.insert_redraw:
    mov     byte [rel line_clear_tail], 0
    call    .line_redraw_tail
.insert_done:
    pop     rax
    pop     r15
    ret

; Return the UTF-8 sequence length at r14 in ecx (malformed bytes count as 1).
.line_utf8_len_at_cursor:
    movzx   eax, byte [r12 + r14]
    cmp     al, 0xC0
    jb      .utf8_one
    cmp     al, 0xE0
    jb      .utf8_two
    cmp     al, 0xF0
    jb      .utf8_three
    mov     ecx, 4
    ret
.utf8_three:
    mov     ecx, 3
    ret
.utf8_two:
    mov     ecx, 2
    ret
.utf8_one:
    mov     ecx, 1
    ret

; Move one Unicode character to the left in both the VGA and serial cursor.
.line_step_left:
    test    r14, r14
    jz      .line_step_left_done
    dec     r14
.line_left_utf8:
    test    r14, r14
    jz      .line_left_screen
    mov     al, [r12 + r14]
    and     al, 0xC0
    cmp     al, 0x80
    jne     .line_left_screen
    dec     r14
    jmp     .line_left_utf8
.line_left_screen:
    call    .line_screen_left
.line_step_left_done:
    ret

; Emit one existing character to advance the visible cursor without changing
; the input buffer (used by Right and End).
.line_step_right:
    cmp     r14, rbx
    jae     .line_step_right_done
    call    .line_utf8_len_at_cursor
    lea     rax, [r14 + rcx]
    mov     [rel line_move_end], rax
    mov     [rel line_move_index], r14
.line_right_emit:
    mov     rax, [rel line_move_index]
    cmp     rax, [rel line_move_end]
    jae     .line_right_done
    movzx   edi, byte [r12 + rax]
    call    console_putc
    inc     qword [rel line_move_index]
    jmp     .line_right_emit
.line_right_done:
    mov     r14, [rel line_move_end]
.line_step_right_done:
    ret

; Delete the character at the cursor, redraw the remaining suffix and erase
; its old final cell.
.line_delete_at_cursor:
    cmp     r14, rbx
    jae     .line_delete_done
    mov     dword [rel history_nav], 0
    call    .line_utf8_len_at_cursor
    mov     [rel line_delete_len], rcx
    lea     rsi, [r12 + r14]
    add     rsi, [rel line_delete_len]
    lea     rdi, [r12 + r14]
    mov     rcx, rbx
    sub     rcx, r14
    sub     rcx, [rel line_delete_len]
    cld
    rep     movsb
    mov     rax, [rel line_delete_len]
    sub     rbx, rax
    mov     byte [r12 + rbx], 0
    mov     byte [rel line_clear_tail], 1
    call    .line_redraw_tail
.line_delete_done:
    ret

; Draw bytes after the cursor, count glyphs by UTF-8 lead bytes, optionally
; erase the previous tail cell, and move back to the logical cursor position.
.line_redraw_tail:
    push    r15
    push    rax
    mov     [rel line_redraw_index], r14
    mov     qword [rel line_redraw_glyphs], 0
.line_redraw_loop:
    mov     rax, [rel line_redraw_index]
    cmp     rax, rbx
    jae     .line_redraw_done
    movzx   edx, byte [r12 + rax]
    mov     ecx, edx
    and     ecx, 0xC0
    cmp     ecx, 0x80
    je      .line_redraw_byte
    inc     qword [rel line_redraw_glyphs]
.line_redraw_byte:
    mov     edi, edx
    call    console_putc
    inc     qword [rel line_redraw_index]
    jmp     .line_redraw_loop
.line_redraw_done:
    cmp     byte [rel line_clear_tail], 0
    je      .line_redraw_back
    mov     byte [rel line_clear_tail], 0
    mov     edi, ' '
    call    console_putc
    inc     qword [rel line_redraw_glyphs]
.line_redraw_back:
    cmp     qword [rel line_redraw_glyphs], 0
    je      .line_redraw_return
    call    .line_screen_left
    dec     qword [rel line_redraw_glyphs]
    jmp     .line_redraw_back
.line_redraw_return:
    pop     rax
    pop     r15
    ret

.line_screen_left:
    mov     al, 8
    call    serial_putc
    mov     eax, [rel vga_col]
    test    eax, eax
    jz      .line_screen_prev_row
    dec     eax
    mov     [rel vga_col], eax
    jmp     .line_screen_update
.line_screen_prev_row:
    mov     eax, [rel vga_row]
    test    eax, eax
    jz      .line_screen_update
    dec     eax
    mov     [rel vga_row], eax
    mov     dword [rel vga_col], VGA_COLS - 2
.line_screen_update:
    call    vga_update_cursor
    ret

.got_eof:
    mov     byte [rel line_edit_active], 0
    mov     byte [r12 + rbx], 0
    mov     rax, -1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 4. PIT Channel 2 Delay & RDTSC Calibrated Nanosecond Timer
; ============================================================================

; Internal: wait for exact N PIT ticks (1..65535 in edi) using PIT Channel 2
pit_wait_ticks:
    mov     ecx, edi
    ; Gate CH2 ON (bit 0 = 1), Speaker OFF (bit 1 = 0)
    in      al, PIT_PORT_B
    and     al, 0xFC                    ; clear bits 0,1
    out     PIT_PORT_B, al
    or      al, 0x01                    ; enable CH2 gate
    out     PIT_PORT_B, al

    ; Program CH2: mode 0 (interrupt on terminal count), lobyte/hibyte
    mov     al, 0xB0
    out     PIT_CMD, al
    mov     al, cl
    out     PIT_CH2_DATA, al
    mov     al, ch
    out     PIT_CH2_DATA, al

    ; Poll OUT2 (bit 5 of port 0x61) until high
.wait:
    in      al, PIT_PORT_B
    test    al, 0x20
    jz      .wait
    ret

; void pit_delay_us(uint64 us in rdi)
; Accurate microsecond delay using PIT Channel 2 (supports arbitrary durations).
pit_delay_us:
    push    rbx
    ; Total PIT ticks = us * 1193182 / 1000000
    mov     rax, rdi
    mov     rcx, PIT_FREQ_HZ
    mul     rcx
    mov     rcx, 1000000
    div     rcx
    test    rax, rax
    jnz     .have_ticks
    mov     rax, 1
.have_ticks:
    mov     rbx, rax
.chunk_lp:
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    cmp     rdi, 50000
    jbe     .run_chunk
    mov     rdi, 50000
.run_chunk:
    sub     rbx, rdi
    call    pit_wait_ticks
    jmp     .chunk_lp
.done:
    pop     rbx
    ret

; void timer_init(void)
; Calibrates RDTSC frequency against PIT Channel 2 using a 20 ms window
; (23,864 PIT ticks = 20.0003 ms) for accurate bare-metal tok/s timing.
timer_init:
    push    rbx
    push    r12

    ; Warm up PIT channel 2 briefly (1 ms)
    mov     edi, 1193
    call    pit_wait_ticks

    ; Measure RDTSC across 23,864 PIT ticks (~20.000 ms)
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r12, rax                    ; t0

    mov     edi, 23864
    call    pit_wait_ticks

    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r12                    ; delta_tsc

    ; tsc_hz = (delta_tsc * 1,193,182) / 23864
    mov     rcx, PIT_FREQ_HZ
    mul     rcx                         ; rdx:rax = delta_tsc * PIT_FREQ_HZ
    mov     rcx, 23864
    div     rcx                         ; rax = tsc_hz

    ; Sanity floor (>= 100 MHz) to prevent division by zero in weird emulators
    cmp     rax, 100000000
    jae     .hz_ok
    mov     rax, 2000000000             ; fallback 2.0 GHz
.hz_ok:
    mov     [rel g_tsc_hz], rax

    ; tsc_mhz = (tsc_hz + 500000) / 1000000
    add     rax, 500000
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rel g_tsc_mhz], rax

    pop     r12
    pop     rbx
    ret

; uint64 timer_ns(void) -> rax = nanoseconds since boot (_start)
timer_ns:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_boot_tsc]
    jnc     .pos
    xor     eax, eax
.pos:
    mov     rcx, 1000000000
    mul     rcx                         ; rdx:rax = delta_tsc * 1e9
    div     qword [rel g_tsc_hz]        ; rax = ns
    ret

; ============================================================================
; 5. Clean QEMU / Bochs / VirtualBox Poweroff
; ============================================================================
qemu_shutdown:
    ; QEMU PIIX4 / i440fx / q35 ACPI S5 shutdown
    mov     dx, 0x604
    mov     ax, 0x2000
    out     dx, ax

    ; Older QEMU / Bochs ACPI shutdown
    mov     dx, 0xB004
    mov     ax, 0x2000
    out     dx, ax

    ; VirtualBox ACPI shutdown
    mov     dx, 0x4004
    mov     ax, 0x3400
    out     dx, ax

    ; QEMU isa-debug-exit device (if enabled)
    mov     dx, 0x501
    xor     al, al
    out     dx, al

.halt:
    cli
    hlt
    jmp     .halt

; ============================================================================
; 6. Hard Reset: 0xCF9 PCH first, then 8042 if present, then triple fault
; void machine_reboot(void) — never returns
;
; Every wait is iteration- and/or TSC-capped. Do not call pit_delay_us here:
; pit_wait_ticks polls port 0x61 bit 5 with no timeout. Do not `out` to the
; 8042 if its input buffer is still full — that I/O can stall the CPU forever.
; ============================================================================
machine_reboot:
    cli

    ; Park APs with INIT (all excluding self). Bounded ICR wait; ignore failure.
    mov     rax, [rel g_smp_apic_base]
    test    rax, rax
    jz      .flush
    mov     ecx, 100000
.icr_idle:
    test    dword [rax + APIC_REG_ICR_LO], 0x1000
    jz      .ipi
    pause
    dec     ecx
    jnz     .icr_idle
    jmp     .flush                      ; ICR stuck; skip rather than hang
.ipi:
    mov     dword [rax + APIC_REG_ICR_HI], 0
    mov     dword [rax + APIC_REG_ICR_LO], 0x000C4500

    ; Drain UART TX (LSR.TEMT) so "Rebooting..." and the first marker get out
.flush:
    mov     ecx, 100000
.flush_lp:
    mov     dx, COM1_LSR
    in      al, dx
    test    al, 0x40
    jnz     .do_cf9
    pause
    dec     ecx
    jnz     .flush_lp

.do_cf9:
    lea     rsi, [rel msg_rst_cf9]
    call    reboot_mark
%ifndef REBOOT_TEST_SKIP_CF9
    mov     dx, RST_CNT_PORT
    mov     al, 0x02                    ; SYS_RST
    out     dx, al
    mov     edi, 20
    call    reboot_delay_us
    mov     dx, RST_CNT_PORT
    mov     al, 0x06                    ; SYS_RST | RST_CPU  (hard reset)
    out     dx, al
    mov     edi, 50000
    call    reboot_delay_us
    mov     dx, RST_CNT_PORT
    mov     al, 0x0E                    ; FULL_RST | RST_CPU | SYS_RST
    out     dx, al
    mov     edi, 50000
    call    reboot_delay_us
%endif

    ; 8042 pulse only if a controller is present and accepting commands
.do_kbc:
    lea     rsi, [rel msg_rst_kbc]
    call    reboot_mark
%ifdef REBOOT_TEST_KBC_FF
    mov     al, 0xFF
%elifdef REBOOT_TEST_KBC_STUCK
    mov     al, 0x02                    ; IBF set, not 0xFF
%else
    in      al, PS2_STATUS
%endif
    cmp     al, 0xFF                    ; floating / missing 8042
    je      .do_tf
    mov     ecx, 100000
.kbc_wait:
%ifdef REBOOT_TEST_KBC_STUCK
    mov     al, 0x02
%else
    in      al, PS2_STATUS
%endif
    test    al, 0x02                    ; IBF
    jz      .kbc_go
    pause
    dec     ecx
    jnz     .kbc_wait
    jmp     .do_tf                      ; still full: do not `out` (can stall)
.kbc_go:
    mov     al, KBC_CMD_RESET
    out     PS2_STATUS, al
    mov     edi, 50000
    call    reboot_delay_us

.do_tf:
    lea     rsi, [rel msg_rst_tf]
    call    reboot_mark
    lidt    [rel null_idt_ptr]
    int3
.hang:
    hlt
    jmp     .hang

; void reboot_mark(const char *msg in rsi) — bounded COM1 line, then '\n'
reboot_mark:
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .nl
    inc     rsi
    call    reboot_putc
    jmp     .lp
.nl:
    mov     al, 10
    call    reboot_putc
    ret

; void reboot_putc(uint8 al) — like serial_putc but gives up after 100k polls
reboot_putc:
    mov     r8b, al
    mov     ecx, 100000
    mov     dx, COM1_LSR
.wait:
    in      al, dx
    test    al, 0x20                    ; THRE
    jnz     .go
    pause
    dec     ecx
    jnz     .wait
    ret
.go:
    mov     dx, COM1_PORT
    mov     al, r8b
    out     dx, al
    ret

; void reboot_delay_us(uint32 us in edi) — TSC delay with a hard iteration cap
reboot_delay_us:
    push    rbx
    mov     rax, [rel g_tsc_hz]
    test    rax, rax
    jz      .spin
    mov     ecx, edi
    test    ecx, ecx
    jnz     .have_us
    mov     ecx, 1
.have_us:
    mul     rcx                         ; rdx:rax = tsc_hz * us
    mov     rcx, 1000000
    cmp     rdx, rcx
    jae     .spin                       ; pathological; fall back
    div     rcx                         ; rax = ticks
    mov     rbx, rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rbx, rax                    ; deadline
    mov     ecx, 20000000               ; hard cap (~tens of ms even if TSC is odd)
.tsc_lp:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rbx
    jae     .done
    pause
    dec     ecx
    jnz     .tsc_lp
    jmp     .done
.spin:
    mov     ecx, edi
    shl     ecx, 8                      ; ~256 loops/us, conservative
    test    ecx, ecx
    jnz     .spin_lp
    mov     ecx, 256
.spin_lp:
    pause
    dec     ecx
    jnz     .spin_lp
.done:
    pop     rbx
    ret

; Poll COM1 and keyboard while inference runs. Ctrl-R/BREAK resets, Ctrl-C or
; Escape requests a clean stop, and ordinary typed bytes are queued for the REPL.
check_reboot_key:
    call    serial_try_getc
    cmp     eax, REBOOT_KEY
    je      machine_reboot
    cmp     eax, 3                      ; Ctrl-C on a serial console
    je      .cancel
    cmp     eax, -1
    je      .poll_keyboard
    cmp     eax, 0xFF
    ja      .done
    mov     edi, eax
    call    console_pending_push
    ret
.poll_keyboard:
    call    ps2_try_getc
    cmp     eax, REBOOT_KEY
    je      machine_reboot
    cmp     eax, 27                     ; Escape
    je      .cancel
    cmp     eax, KEY_UP                 ; do not queue synthetic editor keys
    je      .done
    cmp     eax, -1
    je      .done
    cmp     eax, 0xFF
    ja      .done
    mov     edi, eax
    call    console_pending_push
    ret
.cancel:
    mov     byte [rel g_cancel_requested], 1
.done:
    ret

; Single-producer/single-consumer byte queue for keys pressed during inference.
console_pending_push:
    movzx   ecx, byte [rel pending_key_head]
    mov     eax, ecx
    inc     eax
    and     eax, 0xFF
    cmp     al, [rel pending_key_tail]
    je      .full
    lea     rdx, [rel pending_key_buf]
    mov     [rdx + rcx], dil
    mov     [rel pending_key_head], al
.full:
    ret

console_pending_pop:
    movzx   ecx, byte [rel pending_key_tail]
    cmp     cl, [rel pending_key_head]
    je      .empty
    lea     rdx, [rel pending_key_buf]
    movzx   eax, byte [rdx + rcx]
    inc     ecx
    and     ecx, 0xFF
    mov     [rel pending_key_tail], cl
    ret
.empty:
    mov     eax, -1
    ret

; ============================================================================
; Read-only Lookup Tables
; ============================================================================
section .rodata

align 8
md_fence_open:   db "+-- ", 0
md_fence_default: db "code", 0
md_fence_suffix: db " --+", 0
md_fence_close: db "+-----------+", 0

null_idt_ptr:   dw 0
                dq 0
msg_rst_cf9:    db "rst:cf9", 0
msg_rst_kbc:    db "rst:kbc", 0
msg_rst_tf:     db "rst:tf", 0

; Cyrillic U+0410..U+044F (А..Я, а..я) -> single-char ASCII translit for VGA
cyr_ascii_tbl:
    ; А Б В Г Д Е Ж З И Й К Л М Н О П Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я
    db 'A','B','V','G','D','E','Z','Z','I','Y','K','L','M','N','O','P'
    db 'R','S','T','U','F','H','C','C','S','S',"'",'Y',"'",'E','U','A'
    ; а б в г д е ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я
    db 'a','b','v','g','d','e','z','z','i','y','k','l','m','n','o','p'
    db 'r','s','t','u','f','h','c','c','s','s',"'",'y',"'",'e','u','a'

; Latin-American (latam, nodeadkeys) Set 1 -> ASCII (unshifted, 128 bytes).
ps2_tbl_norm:
    db 0,   27,  '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', "'", 0,   8,   9
    db 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '`', '+', 10,  0,   'a', 's'
    db 'd', 'f', 'g', 'h', 'j', 'k', 'l', 0,   0,   '|', 0,   '}', 'z', 'x', 'c', 'v'
    db 'b', 'n', 'm', ',', '.', '-', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

; Latin-American (latam, nodeadkeys) Set 1 -> ASCII (shifted, 128 bytes).
ps2_tbl_shift:
    db 0,   27,  '!', '"', '#', '$', '%', '&', '/', '(', ')', '=', '?', 0,   8,   9
    db 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '^', '*', 10,  0,   'A', 'S'
    db 'D', 'F', 'G', 'H', 'J', 'K', 'L', 0,   0,   0,   0,   ']', 'Z', 'X', 'C', 'V'
    db 'B', 'N', 'M', ';', ':', '_', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

utf8_ntilde:          db 0xC3, 0xB1, 0
utf8_Ntilde:         db 0xC3, 0x91, 0
utf8_iquest:         db 0xC2, 0xBF, 0
utf8_iexcl:          db 0xC2, 0xA1, 0
utf8_degree:         db 0xC2, 0xB0, 0
utf8_acute_spacing:  db 0xC2, 0xB4, 0
utf8_diaeresis_spacing: db 0xC2, 0xA8, 0
utf8_a_acute:        db 0xC3, 0xA1, 0
utf8_A_acute:        db 0xC3, 0x81, 0
utf8_e_acute:        db 0xC3, 0xA9, 0
utf8_E_acute:        db 0xC3, 0x89, 0
utf8_i_acute:        db 0xC3, 0xAD, 0
utf8_I_acute:        db 0xC3, 0x8D, 0
utf8_o_acute:        db 0xC3, 0xB3, 0
utf8_O_acute:        db 0xC3, 0x93, 0
utf8_u_acute:        db 0xC3, 0xBA, 0
utf8_U_acute:        db 0xC3, 0x9A, 0
utf8_u_umlaut:       db 0xC3, 0xBC, 0
utf8_U_umlaut:       db 0xC3, 0x9C, 0

; ============================================================================
; Driver State (.bss)
; ============================================================================
section .bss
alignb 8
scrollback_buf:         resw SCROLLBACK_LINES * VGA_COLS
scrollback_live_buf:    resw VGA_ROWS * VGA_COLS
scrollback_head:        resd 1
scrollback_count:       resd 1
scrollback_view:        resd 1
scrollback_saved:       resb 1
scrollback_cursor_hidden: resb 1
alignb 8
md_line_len:    resq 1
md_line_buf:    resb 1024
md_active:      resb 1
md_in_code:     resb 1
md_inline_code: resb 1
md_inline_bold: resb 1
alignb 8
g_tsc_hz:       resq 1
g_tsc_mhz:      resq 1
g_vga_base:     resq 1                  ; VGA_MEM (set in boot.asm) or fbcon shadow
vga_row:        resd 1
vga_col:        resd 1
utf8_cp:        resd 1
utf8_rem:       resd 1
vga_attr:       resb 1
vga_wrap_buf:   resb VGA_COLS
ps2_shift:      resb 1
ps2_extended:  resb 1
ps2_altgr:      resb 1
readline_dead_key: resb 1
line_edit_active: resb 1
line_clear_tail: resb 1
line_insert_byte: resb 2
alignb 4
history_head: resd 1
history_count: resd 1
history_nav: resd 1
pending_key_head: resb 1
pending_key_tail: resb 1
alignb 8
history_draft: resb LINE_BUF_SIZE
history_buf: resb 16 * LINE_BUF_SIZE
line_insert_src: resq 1
line_insert_len: resq 1
line_redraw_index: resq 1
line_redraw_glyphs: resq 1
line_move_end: resq 1
line_move_index: resq 1
line_delete_len: resq 1
pending_key_buf: resb 256
last_was_cr:    resb 1
