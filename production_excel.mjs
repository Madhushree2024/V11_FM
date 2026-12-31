import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';

const runtime = path.resolve(path.dirname(process.execPath), '..');
const require = createRequire(path.join(runtime, 'production-build.cjs'));
const {Workbook, SpreadsheetFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const rows = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const book = Workbook.create();
const sheet = book.worksheets.add('Production scans');
sheet.getRange('A1:F1').values = [['Detected at (local)', 'Scan ID', 'Detected plates', 'Expected plates', 'Result', 'Plate size']];
sheet.getRange('A1:F1').format.fill = '#25563E';
sheet.getRange('A1:F1').format.font.color = '#FFFFFF';
sheet.getRange('A1:F1').format.font.bold = true;
for (const [column, width] of Object.entries({A:23,B:42,C:18,D:18,E:18,F:24})) {
  sheet.getRange(column + '1').format.columnWidth = width;
}
if (rows.length) sheet.getRange('A2:F'+(rows.length+1)).values = rows;
const output = await SpreadsheetFile.exportXlsx(book);
await output.save(process.argv[2]);

