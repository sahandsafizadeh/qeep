package persist

import (
	"archive/zip"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

func Archive(dir string, path string) (err error) {
	f, err := os.Create(path) // #nosec G304
	if err != nil {
		return err
	}

	defer func() {
		if dferr := f.Close(); err == nil && dferr != nil {
			err = dferr
		}
		if err != nil {
			_ = os.Remove(path)
		}
	}()

	err = writeModelArchive(f, dir)
	if err != nil {
		return err
	}

	return nil
}

func Extract(path string, dir string) (err error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return err
	}

	defer func() {
		if dferr := zr.Close(); err == nil && dferr != nil {
			err = dferr
		}
	}()

	err = extractModelArchive(&zr.Reader, dir)
	if err != nil {
		return err
	}

	return nil
}

func writeModelArchive(f *os.File, dir string) (err error) {
	zw := zip.NewWriter(f)

	defer func() {
		if dferr := zw.Close(); err == nil && dferr != nil {
			err = dferr
		}
	}()

	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}

	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			continue
		}

		name := entry.Name()

		err = archiveFile(zw, dir, name)
		if err != nil {
			return fmt.Errorf("failed to archive %q file: %w", name, err)
		}
	}

	return nil
}

func extractModelArchive(zr *zip.Reader, dir string) (err error) {
	for _, zf := range zr.File {
		if !zf.Mode().IsRegular() {
			return fmt.Errorf("unexpected archive entry %q: expected a regular file", zf.Name)
		}

		err = extractFile(zf, dir)
		if err != nil {
			return fmt.Errorf("failed to extract %q file: %w", zf.Name, err)
		}
	}

	return nil
}

func archiveFile(zw *zip.Writer, dir string, name string) (err error) {
	dst, err := zw.Create(name)
	if err != nil {
		return err
	}

	path := filepath.Join(dir, name)

	src, err := os.Open(path) // #nosec G304
	if err != nil {
		return err
	}

	defer func() {
		if dferr := src.Close(); err == nil && dferr != nil {
			err = dferr
		}
	}()

	_, err = io.Copy(dst, src)
	if err != nil {
		return err
	}

	return nil
}

func extractFile(zf *zip.File, dir string) (err error) {
	path := filepath.Join(dir, zf.Name) // #nosec G305

	dst, err := os.Create(path) // #nosec G304
	if err != nil {
		return err
	}

	defer func() {
		if dferr := dst.Close(); err == nil && dferr != nil {
			err = dferr
		}
	}()

	src, err := zf.Open()
	if err != nil {
		return err
	}

	defer func() {
		if dferr := src.Close(); err == nil && dferr != nil {
			err = dferr
		}
	}()

	_, err = io.Copy(dst, src) // #nosec G110
	if err != nil {
		return err
	}

	return nil
}
